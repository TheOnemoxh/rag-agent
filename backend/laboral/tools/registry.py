"""The agent's tools: a closed list with validated inputs and no network or file access."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from laboral import retrieval
from laboral.embeddings import Embedder
from laboral.tools import calculators, holidays
from laboral.tools.wages import FIRST_YEAR, LAST_YEAR, wage_parameters

log = logging.getLogger(__name__)


@dataclass
class ToolContext:
    session: AsyncSession
    embedder: Embedder
    top_k: int = 6


@dataclass
class ToolOutput:
    content: str  # what the model reads (JSON text)
    data: dict[str, Any] = field(default_factory=dict)  # what the UI shows
    sources: list[str] = field(default_factory=list)  # citable labels this result exposed
    is_error: bool = False


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchLawArgs(_Args):
    query: str = Field(
        min_length=3,
        max_length=300,
        description="Consulta en español, con los términos jurídicos relevantes.",
    )
    include_repealed: bool = Field(
        default=False, description="Incluir artículos derogados (solo para preguntas históricas)."
    )


class GetArticleArgs(_Args):
    number: str = Field(
        pattern=r"^\d{1,4}\s*-?\s*[A-Za-z]?$", description="Número del artículo, p. ej. 64 o 161A."
    )
    law: Literal["CST", "L2466_2025"] = Field(
        default="CST",
        description="CST (Código Sustantivo del Trabajo) o L2466_2025 (reforma laboral de 2025).",
    )


class SettlementArgs(_Args):
    monthly_salary: float = Field(gt=0, description="Salario mensual en pesos colombianos.")
    start_date: date = Field(description="Fecha de inicio del contrato (AAAA-MM-DD).")
    end_date: date = Field(description="Fecha de terminación (AAAA-MM-DD).")
    salario_integral: bool = False
    vacation_days_taken: float = Field(
        default=0,
        ge=0,
        description="Días hábiles de vacaciones ya disfrutados en todo el contrato.",
    )


class SeveranceArgs(_Args):
    monthly_salary: float = Field(gt=0)
    start_date: date
    end_date: date = Field(description="Fecha del despido (AAAA-MM-DD).")
    contract_type: Literal["indefinido", "fijo", "obra_labor"] = "indefinido"
    fixed_term_end: date | None = Field(
        default=None, description="Vencimiento pactado, solo para contratos a término fijo."
    )
    remaining_days_obra: int | None = Field(
        default=None, description="Días que faltaban para terminar la obra, solo obra o labor."
    )


class BusinessDaysArgs(_Args):
    start_date: date = Field(ge=date(1900, 1, 1), le=date(2100, 12, 31))
    end_date: date | None = Field(
        default=None,
        ge=date(1900, 1, 1),
        le=date(2100, 12, 31),
        description="Para contar días hábiles entre fechas (máximo 10 años de diferencia).",
    )
    add_days: int | None = Field(
        default=None, ge=0, le=3650, description="Para sumar días hábiles a start_date."
    )
    include_saturdays: bool = False

    @model_validator(mode="after")
    def _bounded(self) -> BusinessDaysArgs:
        # Counting walks day by day; an unbounded range would block the event loop.
        if self.end_date is not None and abs((self.end_date - self.start_date).days) > 3660:
            raise ValueError("el rango entre fechas no puede superar 10 años")
        return self


class WageArgs(_Args):
    year: int = Field(ge=FIRST_YEAR, le=LAST_YEAR)


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


async def _search_law(ctx: ToolContext, args: SearchLawArgs) -> ToolOutput:
    hits = await retrieval.search(
        ctx.session,
        ctx.embedder,
        args.query,
        top_k=ctx.top_k,
        include_repealed=args.include_repealed,
    )
    results = [
        {
            "id": h.label,
            "title": h.title,
            "path": h.path,
            "status": h.status,
            "text": h.text,
        }
        for h in hits
    ]
    shown = [
        {**r, "text": r["text"][:280], "url": h.url} for r, h in zip(results, hits, strict=True)
    ]
    return ToolOutput(
        content=_json(
            {"results": results} if results else {"results": [], "note": "sin resultados"}
        ),
        data={"results": shown},
        sources=[h.label for h in hits],
    )


async def _get_article(ctx: ToolContext, args: GetArticleArgs) -> ToolOutput:
    article = await retrieval.find_article(ctx.session, args.number, args.law)
    if article is None:
        return ToolOutput(content=_json({"error": "artículo no encontrado"}), is_error=True)
    payload = {
        "id": article.label,
        "title": article.title,
        "path": article.path,
        "status": article.status,
        "notes": article.notes,
        "text": article.text,
    }
    return ToolOutput(
        content=_json(payload),
        data={"results": [{**payload, "text": article.text[:280], "url": article.url}]},
        sources=[article.label],
    )


async def _settlement(_: ToolContext, args: SettlementArgs) -> ToolOutput:
    result = calculators.calculate_settlement(
        calculators.SettlementInput(
            monthly_salary=Decimal(str(args.monthly_salary)),
            start_date=args.start_date,
            end_date=args.end_date,
            salario_integral=args.salario_integral,
            vacation_days_taken=Decimal(str(args.vacation_days_taken)),
        )
    )
    data = result.model_dump(mode="json")
    sources = sorted({label for item in result.items for label in item.legal_basis})
    return ToolOutput(content=_json(data), data=data, sources=sources)


async def _severance(_: ToolContext, args: SeveranceArgs) -> ToolOutput:
    result = calculators.calculate_severance(
        calculators.SeveranceInput(
            monthly_salary=Decimal(str(args.monthly_salary)),
            start_date=args.start_date,
            end_date=args.end_date,
            contract_type=args.contract_type,
            fixed_term_end=args.fixed_term_end,
            remaining_days_obra=args.remaining_days_obra,
        )
    )
    data = result.model_dump(mode="json")
    return ToolOutput(content=_json(data), data=data, sources=result.legal_basis)


async def _business_days(_: ToolContext, args: BusinessDaysArgs) -> ToolOutput:
    sat = args.include_saturdays
    if args.end_date is not None:
        count = holidays.business_days_between(args.start_date, args.end_date, saturdays=sat)
        data: dict[str, Any] = {"business_days": count}
    elif args.add_days is not None:
        data = {
            "result_date": holidays.add_business_days(args.start_date, args.add_days, saturdays=sat)
        }
    else:
        raise ValueError("give end_date or add_days")
    years = {args.start_date.year, (args.end_date or args.start_date).year}
    data["holidays"] = sorted(d for y in years for d in holidays.holidays(y))
    data["note"] = "Festivos según Ley 51 de 1983 (Ley Emiliani)."
    return ToolOutput(content=_json(data), data=json.loads(_json(data)))


async def _wages(_: ToolContext, args: WageArgs) -> ToolOutput:
    params = wage_parameters(args.year)
    data = {
        "year": params.year,
        "minimum_wage": params.minimum_wage,
        "transport_allowance": params.transport_allowance,
        "source": params.source,
        "provisional": params.provisional,
    }
    return ToolOutput(content=_json(data), data=json.loads(_json(data)))


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[_Args]
    run: Callable[[ToolContext, Any], Awaitable[ToolOutput]]

    def schema(self) -> dict[str, Any]:
        schema = self.args.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return schema


TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool(
            "search_law",
            "Busca en la legislación laboral colombiana (CST y leyes que lo modifican). "
            "Devuelve artículos con su id citable. Úsala antes de afirmar qué dice la ley; "
            "puedes llamarla varias veces con consultas distintas.",
            SearchLawArgs,
            _search_law,
        ),
        Tool(
            "get_article",
            "Trae el texto completo y las notas de vigencia de un artículo por su número.",
            GetArticleArgs,
            _get_article,
        ),
        Tool(
            "calculate_settlement",
            "Calcula la liquidación final: cesantías, intereses, prima y vacaciones. "
            "Úsala para cualquier cifra de liquidación; no hagas cuentas tú.",
            SettlementArgs,
            _settlement,
        ),
        Tool(
            "calculate_severance",
            "Calcula la indemnización por despido sin justa causa (art. 64 CST).",
            SeveranceArgs,
            _severance,
        ),
        Tool(
            "count_business_days",
            "Cuenta días hábiles entre dos fechas o suma días hábiles, con festivos de Colombia.",
            BusinessDaysArgs,
            _business_days,
        ),
        Tool(
            "wage_parameters",
            f"Salario mínimo y auxilio de transporte de un año ({FIRST_YEAR}-{LAST_YEAR}).",
            WageArgs,
            _wages,
        ),
    )
}


async def run_tool(ctx: ToolContext, name: str, raw_args: Any) -> ToolOutput:
    """Validate and run one tool call. Every failure becomes an error result the model can read."""
    tool = TOOLS.get(name)
    if tool is None:
        return ToolOutput(
            content=_json({"error": f"herramienta desconocida: {name}"}), is_error=True
        )
    try:
        args = tool.args.model_validate(raw_args if isinstance(raw_args, dict) else {})
        return await tool.run(ctx, args)
    except ValidationError as exc:
        problems = [
            {"field": ".".join(str(p) for p in e["loc"]), "error": e["msg"]} for e in exc.errors()
        ]
        return ToolOutput(
            content=_json({"error": "argumentos inválidos", "details": problems}), is_error=True
        )
    except (ValueError, ArithmeticError) as exc:
        return ToolOutput(content=_json({"error": str(exc)}), is_error=True)
    except Exception:
        # Last resort: the model gets an error result and the answer goes on.
        log.exception("tool %s failed", name)
        return ToolOutput(
            content=_json({"error": "error interno de la herramienta"}), is_error=True
        )
