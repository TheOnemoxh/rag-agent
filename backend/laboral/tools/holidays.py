"""Colombian public holidays and business-day arithmetic.

Ley 51 de 1983 ("Ley Emiliani") moves most religious and civic holidays to the
following Monday; the Easter-based ones are computed from the date of Easter.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

FIXED = {(1, 1), (5, 1), (7, 20), (8, 7), (12, 8), (12, 25)}
MOVED_TO_MONDAY = {(1, 6), (3, 19), (6, 29), (8, 15), (10, 12), (11, 1), (11, 11)}
# Offsets from Easter Sunday. Ascension, Corpus Christi and Sacred Heart are already
# the Monday they move to.
EASTER_OFFSETS = (-3, -2, 43, 64, 71)


def easter(year: int) -> date:
    """Anonymous Gregorian algorithm (Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return date(year, month, day + 1)


def next_monday(day: date) -> date:
    return day + timedelta(days=(7 - day.weekday()) % 7)


@lru_cache(maxsize=64)
def holidays(year: int) -> frozenset[date]:
    days = {date(year, m, d) for m, d in FIXED}
    days |= {next_monday(date(year, m, d)) for m, d in MOVED_TO_MONDAY}
    sunday = easter(year)
    days |= {sunday + timedelta(days=offset) for offset in EASTER_OFFSETS}
    return frozenset(days)


def is_business_day(day: date, *, saturdays: bool = False) -> bool:
    if day in holidays(day.year):
        return False
    return day.weekday() < (6 if saturdays else 5)


def business_days_between(start: date, end: date, *, saturdays: bool = False) -> int:
    """Business days in the closed interval [start, end]."""
    if end < start:
        start, end = end, start
    count = 0
    day = start
    while day <= end:
        count += is_business_day(day, saturdays=saturdays)
        day += timedelta(days=1)
    return count


def add_business_days(start: date, days: int, *, saturdays: bool = False) -> date:
    """The date ``days`` business days after ``start`` (start itself is not counted)."""
    day = start
    remaining = days
    while remaining > 0:
        day += timedelta(days=1)
        if is_business_day(day, saturdays=saturdays):
            remaining -= 1
    return day
