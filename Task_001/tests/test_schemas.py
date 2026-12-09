"""Тести валідації Pydantic v2 схем та безпечного парсера SQL-умов where_clause."""

import pytest
from pydantic import ValidationError

from plan_execute import Plan, ReplanDecision
from schemas import (
    DeleteRecordsInput,
    DescribeStatsInput,
    DetectAnomaliesInput,
    LinearForecastInput,
    RunQueryInput,
    parse_where_clause,
)


def test_run_query_valid_inputs() -> None:
    inp = RunQueryInput(
        table="sales_2025",
        columns=["month", "revenue"],
        where_clause="month = '2025-07'",
        aggregation="group_by_month_mom",
    )
    assert inp.table == "sales_2025"
    assert inp.aggregation == "group_by_month_mom"


def test_run_query_rejects_unknown_table_and_column() -> None:
    with pytest.raises(ValidationError):
        RunQueryInput(table="users_secret")
    with pytest.raises(ValidationError):
        RunQueryInput(table="sales_2025", columns=["total_sales"])


@pytest.mark.parametrize(
    "bad_where",
    [
        "1=1",
        "month = '2025-07'; DROP TABLE sales_2025",
        "month = '2025-07' -- comment",
        "month = '2025-07' /* comment */",
        "month = '2025-07' OR region = 'Kyiv'",
        "month = '2025-07",
        "month = '2025-\"07'",
    ],
)
def test_where_clause_blocks_sql_injections_and_broken_quotes(bad_where: str) -> None:
    with pytest.raises(ValueError):
        parse_where_clause(bad_where, ("month", "region", "category", "revenue"))


@pytest.mark.parametrize(
    "raw_where,expected_sql,expected_params",
    [
        ("month='2025-07'", "month = ?", ["2025-07"]),
        ("month = '2025-07'", "month = ?", ["2025-07"]),
        ('month = "2025-07"', "month = ?", ["2025-07"]),
        (
            "month  =  '2025-07' and category = \"Electronics\"",
            "month = ? AND category = ?",
            ["2025-07", "Electronics"],
        ),
        (
            "category in ('Electronics', \"Home\")",
            "category IN (?, ?)",
            ["Electronics", "Home"],
        ),
    ],
)
def test_where_clause_normalizes_spaces_quotes_and_case(
    raw_where: str,
    expected_sql: str,
    expected_params: list[str],
) -> None:
    sql, params = parse_where_clause(raw_where, ("month", "category", "region"))
    assert sql == expected_sql
    assert params == expected_params


def test_delete_records_requires_non_empty_where() -> None:
    with pytest.raises(ValidationError):
        DeleteRecordsInput(table="sales_import_staging", where_clause="")
    with pytest.raises(ValidationError):
        DeleteRecordsInput(table="sales_import_staging", where_clause="   ")

    valid = DeleteRecordsInput(
        table="sales_import_staging",
        where_clause="category = 'TEST_IMPORT'",
    )
    assert valid.table == "sales_import_staging"


def test_describe_stats_valid_and_invalid() -> None:
    ok = DescribeStatsInput(data_json="[10, 20, 30.5]")
    assert ok.data_json == "[10, 20, 30.5]"

    for bad in ("not-json", "[]", '{"a": 1}', "[true, false]", '["10", 20]'):
        with pytest.raises(ValidationError):
            DescribeStatsInput(data_json=bad)


def test_detect_anomalies_validation() -> None:
    ok = DetectAnomaliesInput(values=[10, 12, 11, 50], method="iqr")
    assert ok.method == "iqr"

    with pytest.raises(ValidationError):
        DetectAnomaliesInput(values=[10, 12, 11], method="zscore")
    with pytest.raises(ValidationError):
        DetectAnomaliesInput(values=[10, 12, 11, 50], method="mad")  # type: ignore[arg-type]


def test_linear_forecast_validation() -> None:
    ok = LinearForecastInput(values=[100, 110, 120], periods_ahead=3)
    assert ok.periods_ahead == 3

    with pytest.raises(ValidationError):
        LinearForecastInput(values=[100, 110], periods_ahead=3)
    with pytest.raises(ValidationError):
        LinearForecastInput(values=[100, 110, 120], periods_ahead=0)
    with pytest.raises(ValidationError):
        LinearForecastInput(values=[100, 110, 120], periods_ahead=13)


def test_numeric_inputs_reject_nan_and_infinity() -> None:
    # json.loads приймає NaN/Infinity, а float-перевірка типу — теж: без явної перевірки статистика тихо ламається
    with pytest.raises(ValidationError):
        DescribeStatsInput(data_json="[1, NaN, 3]")
    with pytest.raises(ValidationError):
        DescribeStatsInput(data_json="[1, Infinity, 3]")
    with pytest.raises(ValidationError):
        DetectAnomaliesInput(values=[1.0, 2.0, 3.0, float("inf")])
    with pytest.raises(ValidationError):
        LinearForecastInput(values=[1.0, float("nan"), 3.0, 4.0])


def test_linear_forecast_ignore_indices_validation() -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ok = LinearForecastInput(values=vals, periods_ahead=2, ignore_indices=[3, 1, 3])
    assert ok.ignore_indices == [1, 3]  # унікальні та відсортовані

    with pytest.raises(ValidationError):
        LinearForecastInput(values=vals, ignore_indices=[6])  # поза межами ряду
    with pytest.raises(ValidationError):
        LinearForecastInput(values=vals, ignore_indices=[-1])
    with pytest.raises(ValidationError):
        LinearForecastInput(values=vals, ignore_indices=[0, 1, 2, 3])  # лишається <3 точок


def test_plan_validator_limits_and_cleaning() -> None:
    assert Plan(steps=["  крок 1  ", "", "крок 2"]).steps == ["крок 1", "крок 2"]
    with pytest.raises(ValidationError):
        Plan(steps=[])
    with pytest.raises(ValidationError):
        Plan(steps=[f"крок {i}" for i in range(7)])


def test_replan_decision_requires_fields_for_action() -> None:
    assert ReplanDecision(action="continue", reason="далі").new_steps is None
    with pytest.raises(ValidationError):
        ReplanDecision(action="replan", reason="змінюємо стратегію")  # немає new_steps
    with pytest.raises(ValidationError):
        ReplanDecision(action="finish", reason="готово", final_answer="   ")  # порожня відповідь
    with pytest.raises(ValidationError):
        ReplanDecision(action="stop", reason="невідома дія")  # type: ignore[arg-type]
