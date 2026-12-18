from datetime import date

from laboral.tools.holidays import (
    add_business_days,
    business_days_between,
    easter,
    holidays,
    is_business_day,
)


def test_easter_dates():
    assert easter(2024) == date(2024, 3, 31)
    assert easter(2025) == date(2025, 4, 20)
    assert easter(2026) == date(2026, 4, 5)


def test_colombian_holidays_2026():
    expected = {
        date(2026, 1, 1),
        date(2026, 1, 12),  # Reyes, moved to Monday
        date(2026, 3, 23),  # San José, moved
        date(2026, 4, 2),  # Jueves Santo
        date(2026, 4, 3),  # Viernes Santo
        date(2026, 5, 1),
        date(2026, 5, 18),  # Ascensión
        date(2026, 6, 8),  # Corpus Christi
        date(2026, 6, 15),  # Sagrado Corazón
        date(2026, 6, 29),  # San Pedro y San Pablo (already Monday)
        date(2026, 7, 20),
        date(2026, 8, 7),
        date(2026, 8, 17),  # Asunción, moved
        date(2026, 10, 12),
        date(2026, 11, 2),  # Todos los Santos, moved
        date(2026, 11, 16),  # Independencia de Cartagena, moved
        date(2026, 12, 8),
        date(2026, 12, 25),
    }
    assert holidays(2026) == expected


def test_business_days():
    assert not is_business_day(date(2026, 1, 12))  # holiday
    assert not is_business_day(date(2026, 1, 10))  # Saturday
    assert is_business_day(date(2026, 1, 10), saturdays=True)
    # Week of Jan 12-18, 2026: Monday is Reyes -> 4 business days
    assert business_days_between(date(2026, 1, 12), date(2026, 1, 18)) == 4
    assert business_days_between(date(2026, 1, 18), date(2026, 1, 12)) == 4
    # Friday Jan 9 + 1 business day skips the weekend and the Monday holiday
    assert add_business_days(date(2026, 1, 9), 1) == date(2026, 1, 13)
    assert add_business_days(date(2026, 1, 9), 0) == date(2026, 1, 9)
