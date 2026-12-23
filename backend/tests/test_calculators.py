from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from laboral.config import local_today
from laboral.tools.calculators import (
    SettlementInput,
    SeveranceInput,
    calculate_settlement,
    calculate_severance,
    days360,
    pesos,
)
from laboral.tools.wages import wage_parameters


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (date(2024, 1, 1), date(2024, 12, 31), 360),
        (date(2025, 2, 1), date(2025, 2, 28), 30),  # February counts as a full month
        (date(2025, 1, 31), date(2025, 1, 31), 1),
        (date(2025, 3, 1), date(2025, 8, 15), 165),
        (date(2023, 9, 1), date(2025, 11, 30), 810),
        (date(2025, 5, 2), date(2025, 5, 1), 0),
        (date(2025, 2, 28), date(2025, 3, 31), 31),  # last day of February counts as day 30
        (date(2024, 2, 29), date(2024, 3, 31), 31),  # leap year
        (date(2025, 2, 28), date(2025, 2, 28), 1),
        (date(2025, 1, 31), date(2025, 2, 28), 31),  # 1 day in January + all February
    ],
)
def test_days360(start, end, expected):
    assert days360(start, end) == expected


def test_pesos_rounds_half_up():
    assert pesos(Decimal("202937.5")) == Decimal("202938")
    assert pesos(Decimal("10.49")) == Decimal("10")


def test_settlement_minimum_wage_includes_transport_allowance():
    result = calculate_settlement(
        SettlementInput(
            monthly_salary=Decimal("1423500"),
            start_date=date(2025, 3, 1),
            end_date=date(2025, 8, 15),
        )
    )
    amounts = {item.concept: item.amount for item in result.items}
    assert result.includes_transport_allowance
    assert amounts == {
        "Cesantías": Decimal("744104"),
        "Intereses sobre cesantías": Decimal("40926"),
        "Prima de servicios": Decimal("202938"),
        "Vacaciones no disfrutadas": Decimal("326219"),
    }
    assert result.total == Decimal("1314187")
    assert {"CST-249", "CST-306", "CST-186"} <= {
        label for item in result.items for label in item.legal_basis
    }


def test_settlement_counts_only_current_year_and_semester():
    result = calculate_settlement(
        SettlementInput(
            monthly_salary=Decimal("5000000"),
            start_date=date(2020, 6, 1),
            end_date=date(2025, 3, 31),
            vacation_days_taken=Decimal(60),
        )
    )
    items = {item.concept: item for item in result.items}
    assert not result.includes_transport_allowance
    assert items["Cesantías"].days == 90
    assert items["Prima de servicios"].days == 90
    # 1740 days worked -> 72.5 vacation days earned, 60 taken
    assert items["Vacaciones no disfrutadas"].days == Decimal("12.50")
    assert items["Vacaciones no disfrutadas"].amount == Decimal("2083333")


def test_settlement_salario_integral_only_pays_vacations():
    result = calculate_settlement(
        SettlementInput(
            monthly_salary=Decimal("25000000"),
            start_date=date(2025, 1, 1),
            end_date=date(2025, 12, 31),
            salario_integral=True,
            vacation_days_taken=Decimal(15),
        )
    )
    assert [item.concept for item in result.items] == ["Vacaciones no disfrutadas"]
    assert result.total == 0
    assert any("integral" in a for a in result.assumptions)


def test_settlement_rejects_bad_dates_and_unknown_years():
    with pytest.raises(ValidationError):
        SettlementInput(
            monthly_salary=Decimal(1), start_date=date(2025, 2, 1), end_date=date(2025, 1, 1)
        )
    with pytest.raises(ValidationError):
        SettlementInput(
            monthly_salary=Decimal(1), start_date=date(2019, 1, 1), end_date=date(2019, 2, 1)
        )
    with pytest.raises(ValidationError):
        SettlementInput(
            monthly_salary=Decimal(1), start_date=date(1950, 1, 1), end_date=date(2025, 2, 1)
        )


def test_severance_indefinite_below_ten_minimum_wages():
    result = calculate_severance(
        SeveranceInput(
            monthly_salary=Decimal("2500000"),
            start_date=date(2023, 9, 1),
            end_date=date(2025, 11, 30),
        )
    )
    assert result.days_of_salary == Decimal("55.00")
    assert result.amount == Decimal("4583333")
    assert result.legal_basis == ["CST-64"]


def test_severance_indefinite_first_year_is_thirty_days_even_if_shorter():
    result = calculate_severance(
        SeveranceInput(
            monthly_salary=Decimal("3000000"),
            start_date=date(2025, 1, 1),
            end_date=date(2025, 3, 31),
        )
    )
    assert result.days_of_salary == 30
    assert result.amount == Decimal("3000000")


def test_severance_indefinite_high_salary():
    result = calculate_severance(
        SeveranceInput(
            monthly_salary=Decimal("20000000"),
            start_date=date(2023, 1, 1),
            end_date=date(2024, 12, 31),
        )
    )
    # Art. 64 lit. b: 20 days for the first year plus 15 for each later year.
    assert result.days_of_salary == 35
    assert result.amount == Decimal("23333333")
    assert "10 SMMLV o más" in result.rule


def test_severance_fixed_term_pays_remaining_time_with_fifteen_day_floor():
    long_rest = calculate_severance(
        SeveranceInput(
            monthly_salary=Decimal("3000000"),
            start_date=date(2025, 1, 1),
            end_date=date(2025, 6, 30),
            contract_type="fijo",
            fixed_term_end=date(2025, 12, 31),
        )
    )
    assert long_rest.amount == Decimal("18000000")
    short_rest = calculate_severance(
        SeveranceInput(
            monthly_salary=Decimal("3000000"),
            start_date=date(2025, 1, 1),
            end_date=date(2025, 6, 30),
            contract_type="fijo",
            fixed_term_end=date(2025, 7, 5),
        )
    )
    assert short_rest.days_of_salary == 15
    assert short_rest.amount == Decimal("1500000")


def test_severance_obra_labor_floor():
    result = calculate_severance(
        SeveranceInput(
            monthly_salary=Decimal("3000000"),
            start_date=date(2025, 1, 1),
            end_date=date(2025, 6, 30),
            contract_type="obra_labor",
            remaining_days_obra=10,
        )
    )
    assert result.days_of_salary == 15


@pytest.mark.parametrize(
    "kwargs",
    [
        {"contract_type": "fijo"},
        {"contract_type": "fijo", "fixed_term_end": date(2025, 1, 1)},
        {"contract_type": "obra_labor"},
        {"end_date": date(2024, 1, 1)},
    ],
)
def test_severance_validation(kwargs):
    base = {
        "monthly_salary": Decimal("3000000"),
        "start_date": date(2025, 1, 1),
        "end_date": date(2025, 6, 30),
    }
    with pytest.raises(ValidationError):
        SeveranceInput(**{**base, **kwargs})


def test_wage_parameters():
    params = wage_parameters(2026)
    assert params.minimum_wage == Decimal("1750905")
    assert params.transport_allowance == Decimal("249095")
    with pytest.raises(ValueError, match="no hay salario mínimo registrado para 1990"):
        wage_parameters(1990)
    upcoming = wage_parameters(2027)
    assert upcoming.minimum_wage == Decimal("1927746") and upcoming.provisional


def test_wage_table_covers_the_current_year():
    # Fails on January 1 if nobody loaded the new decree: update data/wages.yaml.
    wage_parameters(local_today().year)


def test_severance_flags_the_transitional_paragraph():
    result = calculate_severance(
        SeveranceInput(
            monthly_salary=Decimal("3000000"),
            start_date=date(1990, 5, 1),
            end_date=date(2026, 5, 1),
        )
    )
    # 10+ years on 27 Dec 2002: Ley 50 de 1990 table, 45 days + 40 per additional year.
    assert "Ley 50 de 1990" in result.rule
    assert result.days_of_salary == Decimal("1445.11")


def test_integral_salary_needs_thirteen_minimum_wages():
    with pytest.raises(ValidationError, match="13 SMMLV"):
        SettlementInput(
            monthly_salary=Decimal("5000000"),
            start_date=date(2025, 1, 1),
            end_date=date(2025, 6, 30),
            salario_integral=True,
        )


def test_severance_before_1991_contracts_use_the_ley_50_table():
    # Started before 27 Dec 1992 with 10+ years then: 45 days + 40 per additional year.
    result = calculate_severance(
        SeveranceInput(
            monthly_salary=Decimal("3000000"),
            start_date=date(1992, 12, 27),
            end_date=date(2026, 12, 27),
        )
    )
    assert "Ley 50 de 1990" in result.rule
    # 45 + 40 x 33 years, plus one day: both the first and the last day are worked days.
    assert result.days_of_salary == Decimal("1365.11")
    later = calculate_severance(
        SeveranceInput(
            monthly_salary=Decimal("3000000"),
            start_date=date(1992, 12, 28),
            end_date=date(2026, 12, 28),
        )
    )
    assert "Ley 50 de 1990" not in later.rule
