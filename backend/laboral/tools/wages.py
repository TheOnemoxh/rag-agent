"""Statutory monthly minimum wage (SMMLV) and transport allowance, in COP."""

from __future__ import annotations

from decimal import Decimal
from typing import NamedTuple


class WageParameters(NamedTuple):
    year: int
    minimum_wage: Decimal
    transport_allowance: Decimal
    source: str


_TABLE = {
    2020: ("877803", "102854", "Decretos 2360 y 2361 de 2019"),
    2021: ("908526", "106454", "Decretos 1785 y 1786 de 2020"),
    2022: ("1000000", "117172", "Decretos 1724 y 1725 de 2021"),
    2023: ("1160000", "140606", "Decretos 2613 y 2614 de 2022"),
    2024: ("1300000", "162000", "Decretos 2292 y 2293 de 2023"),
    2025: ("1423500", "200000", "Decretos 1572 y 1573 de 2024"),
    2026: ("1750905", "249095", "Decretos 1469 y 1470 de 2025; Decreto 0159 de 2026"),
}

FIRST_YEAR = min(_TABLE)
LAST_YEAR = max(_TABLE)


def wage_parameters(year: int) -> WageParameters:
    if year not in _TABLE:
        raise ValueError(f"no wage data for {year}; available years: {FIRST_YEAR}-{LAST_YEAR}")
    wage, transport, source = _TABLE[year]
    return WageParameters(year, Decimal(wage), Decimal(transport), source)
