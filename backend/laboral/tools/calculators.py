"""Deterministic labor-law arithmetic. The language model never does these sums.

Conventions used by Colombian payroll practice:

* Time is counted on a 360-day commercial year with 30-day months (``days360``).
* Cesantías and the prima are computed on salary plus the transport allowance when
  the salary is at most two minimum wages; vacations exclude the allowance.
* Amounts are rounded to whole pesos at the end, never in intermediate steps.
"""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from laboral.tools.wages import wage_parameters

ContractType = Literal["indefinido", "fijo", "obra_labor"]
ZERO = Decimal(0)


def pesos(amount: Decimal) -> Decimal:
    return amount.quantize(Decimal(1), rounding=ROUND_HALF_UP)


def days360(start: date, end: date) -> int:
    """Days in [start, end] counting every month as 30 days, both ends included.

    The last day of a month counts as day 30 at either end, so a contract from
    28 February to 31 March is 31 days (1 in February, 30 in March).
    """
    if end < start:
        return 0
    start_last = calendar.monthrange(start.year, start.month)[1]
    d1 = 30 if start.day == start_last else min(start.day, 30)
    end_last = calendar.monthrange(end.year, end.month)[1]
    d2 = 30 if end.day == end_last else min(end.day, 30)
    return (end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1) + 1


class LineItem(BaseModel):
    concept: str
    days: Decimal
    base: Decimal
    amount: Decimal
    formula: str
    legal_basis: list[str]


class SettlementInput(BaseModel):
    monthly_salary: Decimal = Field(gt=0, le=Decimal("1000000000"))
    start_date: date
    end_date: date
    salario_integral: bool = False
    vacation_days_taken: Decimal = Field(default=ZERO, ge=0)

    @model_validator(mode="after")
    def _dates(self) -> SettlementInput:
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        if self.end_date.year - self.start_date.year > 60:
            raise ValueError("employment longer than 60 years is not plausible")
        minimum = wage_parameters(self.end_date.year).minimum_wage  # fails outside known years
        if self.salario_integral and self.monthly_salary < 13 * minimum:
            raise ValueError(
                f"un salario integral no puede ser menor a 13 SMMLV ({13 * minimum:,} COP en "
                f"{self.end_date.year}; art. 132 CST)"
            )
        return self


class SettlementResult(BaseModel):
    items: list[LineItem]
    total: Decimal
    includes_transport_allowance: bool
    assumptions: list[str]


def calculate_settlement(data: SettlementInput) -> SettlementResult:
    params = wage_parameters(data.end_date.year)
    salary = data.monthly_salary
    with_transport = not data.salario_integral and salary <= 2 * params.minimum_wage
    base = salary + (params.transport_allowance if with_transport else ZERO)
    items: list[LineItem] = []
    assumptions = [
        "Salario constante durante todo el contrato.",
        "Cesantías de años anteriores ya consignadas al fondo; se liquida el año en curso.",
        "Prima del semestre anterior ya pagada; se liquida el semestre en curso.",
    ]
    if params.provisional:
        assumptions.append(
            f"Salario mínimo de {params.year} según el acuerdo anunciado; el decreto aún no "
            "se ha publicado."
        )

    year_start = max(data.start_date, date(data.end_date.year, 1, 1))
    semester_start = max(
        data.start_date, date(data.end_date.year, 1 if data.end_date.month <= 6 else 7, 1)
    )
    cesantias_days = days360(year_start, data.end_date)
    prima_days = days360(semester_start, data.end_date)
    total_days = days360(data.start_date, data.end_date)

    if data.salario_integral:
        assumptions.append(
            "Salario integral: ya incluye cesantías, intereses y prima (art. 132 CST)."
        )
    else:
        cesantias = base * cesantias_days / 360
        items.append(
            LineItem(
                concept="Cesantías",
                days=Decimal(cesantias_days),
                base=base,
                amount=pesos(cesantias),
                formula="base × días / 360",
                legal_basis=["CST-249", "CST-253"],
            )
        )
        interest = cesantias * cesantias_days * Decimal("0.12") / 360
        items.append(
            LineItem(
                concept="Intereses sobre cesantías",
                days=Decimal(cesantias_days),
                base=pesos(cesantias),
                amount=pesos(interest),
                # Ley 52 de 1975, art. 1. The Senate base does not publish that law, so it
                # is named in the formula instead of cited as a corpus article.
                formula="cesantías × días × 12% / 360 (Ley 52 de 1975)",
                legal_basis=[],
            )
        )
        prima = base * prima_days / 360
        items.append(
            LineItem(
                concept="Prima de servicios",
                days=Decimal(prima_days),
                base=base,
                amount=pesos(prima),
                formula="base × días del semestre / 360",
                legal_basis=["CST-306"],
            )
        )

    earned = Decimal(total_days) * 15 / 360
    pending = max(earned - data.vacation_days_taken, ZERO)
    vacations = salary * pending / 30
    items.append(
        LineItem(
            concept="Vacaciones no disfrutadas",
            days=pending.quantize(Decimal("0.01")),
            base=salary,
            amount=pesos(vacations),
            formula="salario / 30 × (días trabajados × 15 / 360 − días disfrutados)",
            legal_basis=["CST-186", "CST-189"],
        )
    )
    if with_transport:
        assumptions.append(
            f"El salario no supera 2 SMMLV de {params.year}: la base de cesantías y prima "
            f"incluye el auxilio de transporte ({params.transport_allowance:,} COP)."
        )
    return SettlementResult(
        items=items,
        total=sum((item.amount for item in items), ZERO),
        includes_transport_allowance=with_transport,
        assumptions=assumptions,
    )


# Ley 789 de 2002 took effect on 2002-12-27; ten years of service before that keep the old table.
TRANSITIONAL_CUTOFF = date(1992, 12, 27)


class SeveranceInput(BaseModel):
    monthly_salary: Decimal = Field(gt=0, le=Decimal("1000000000"))
    start_date: date
    end_date: date
    contract_type: ContractType = "indefinido"
    fixed_term_end: date | None = None
    remaining_days_obra: int | None = Field(default=None, ge=0, le=3650)

    @model_validator(mode="after")
    def _check(self) -> SeveranceInput:
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        if self.contract_type == "fijo" and self.fixed_term_end is None:
            raise ValueError("fixed_term_end is required for a fixed-term contract")
        if (
            self.contract_type == "fijo"
            and self.fixed_term_end
            and (self.fixed_term_end < self.end_date)
        ):
            raise ValueError("fixed_term_end must be on or after end_date")
        if self.contract_type == "obra_labor" and self.remaining_days_obra is None:
            raise ValueError("remaining_days_obra is required for an obra o labor contract")
        wage_parameters(self.end_date.year)
        return self


class SeveranceResult(BaseModel):
    days_of_salary: Decimal
    daily_salary: Decimal
    amount: Decimal
    rule: str
    legal_basis: list[str]


def calculate_severance(data: SeveranceInput) -> SeveranceResult:
    """Indemnización por terminación sin justa causa (art. 64 CST)."""
    daily = data.monthly_salary / 30
    if data.contract_type == "fijo":
        if data.fixed_term_end is None:  # the input validator requires it
            raise ValueError("fixed_term_end is required for a fixed-term contract")
        remaining = days360(data.end_date + timedelta(days=1), data.fixed_term_end)
        days = Decimal(max(remaining, 15))
        rule = "Término fijo: salarios del tiempo que faltaba para el vencimiento (mínimo 15 días)."
    elif data.contract_type == "obra_labor":
        if data.remaining_days_obra is None:  # the input validator requires it
            raise ValueError("remaining_days_obra is required for an obra o labor contract")
        days = Decimal(max(data.remaining_days_obra, 15))
        rule = (
            "Obra o labor: salarios del tiempo que faltaba para terminar la obra (mínimo 15 días)."
        )
    else:
        minimum = wage_parameters(data.end_date.year).minimum_wage
        worked = days360(data.start_date, data.end_date)
        extra_years = Decimal(max(worked - 360, 0)) / 360
        if data.start_date <= TRANSITIONAL_CUTOFF:
            # Parágrafo transitorio del art. 64: 10+ years of service on 27 Dec 2002 keep
            # the Ley 50 de 1990 table, whose 10-years-or-more tier is 45 days for the first
            # year and 40 for each additional one, whatever the salary.
            days = Decimal(45) + 40 * extra_years
            rule = (
                "Indefinido, 10 o más años de servicio al 27 de diciembre de 2002 (parágrafo "
                "transitorio del art. 64, tabla de la Ley 50 de 1990): 45 días por el primer año "
                "y 40 por cada año adicional, proporcional por fracción. Supone servicio continuo "
                "con el mismo empleador."
            )
        elif data.monthly_salary < 10 * minimum:
            days = Decimal(30) + 20 * extra_years
            rule = (
                "Indefinido, salario menor a 10 SMMLV: 30 días por el primer año y 20 por cada "
                "año adicional, proporcional por fracción."
            )
        else:
            days = Decimal(20) + 15 * extra_years
            rule = (
                "Indefinido, salario de 10 SMMLV o más: 20 días por el primer año y 15 por cada "
                "año adicional, proporcional por fracción."
            )
    return SeveranceResult(
        days_of_salary=days.quantize(Decimal("0.01")),
        daily_salary=daily.quantize(Decimal("0.01")),
        amount=pesos(daily * days),
        rule=rule,
        legal_basis=["CST-64"],
    )
