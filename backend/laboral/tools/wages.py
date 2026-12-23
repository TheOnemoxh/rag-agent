"""Statutory monthly minimum wage (SMMLV) and transport allowance, in COP.

The figures live in ``data/wages.yaml`` so that the yearly update is a data change.
"""

from __future__ import annotations

from decimal import Decimal
from functools import cache
from typing import NamedTuple

import yaml

from laboral.config import DATA_DIR

WAGES_FILE = DATA_DIR / "wages.yaml"


class WageParameters(NamedTuple):
    year: int
    minimum_wage: Decimal
    transport_allowance: Decimal
    source: str
    provisional: bool = False


@cache
def _table() -> dict[int, WageParameters]:
    raw = yaml.safe_load(WAGES_FILE.read_text("utf-8"))
    return {
        int(year): WageParameters(
            int(year),
            Decimal(str(row["minimum_wage"])),
            Decimal(str(row["transport_allowance"])),
            str(row["source"]),
            bool(row.get("provisional", False)),
        )
        for year, row in raw.items()
    }


FIRST_YEAR = min(_table())
LAST_YEAR = max(_table())


def wage_parameters(year: int) -> WageParameters:
    table = _table()
    if year not in table:
        raise ValueError(
            f"no hay salario mínimo registrado para {year}; años disponibles: "
            f"{FIRST_YEAR}-{LAST_YEAR}. Si el año ya empezó, el decreto aún no se ha cargado."
        )
    return table[year]
