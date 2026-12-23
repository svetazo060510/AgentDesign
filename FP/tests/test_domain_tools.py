"""Юніт-тести для доменного шару domain_tools.py (контракти, граничні значення, валідація)."""

from __future__ import annotations

import math

import pytest

import domain_tools as tl


def test_catalog_contains_expected_universities() -> None:
    catalog = tl.get_university_catalog()
    assert isinstance(catalog, list)
    assert len(catalog) >= 8


@pytest.mark.parametrize("identifier", ["TUM", "tum", "Technical University of Munich"])
def test_find_university_matches_known_identifiers(identifier: str) -> None:
    uni = tl.find_university(identifier)
    assert uni is not None


def test_find_university_returns_none_for_unknown() -> None:
    assert tl.find_university("Hogwarts School of Witchcraft") is None


def test_search_universities_default_respects_max_results() -> None:
    res = tl.search_universities(max_results=3)
    assert res["status"] == "ok"
    items = res["data"].get("universities") or res["data"].get("results") or []
    assert 1 <= len(items) <= 3


@pytest.mark.parametrize(
    "country",
    ["DE", "Germany", "UK", "NL"],
)
def test_search_universities_filters_by_country(country: str) -> None:
    res = tl.search_universities(country=country)
    assert res["status"] == "ok"
    items = res["data"].get("universities") or res["data"].get("results") or []
    assert len(items) >= 1


def test_search_universities_handles_zero_matches_cleanly() -> None:
    res = tl.search_universities(country="DE", field="Astrobiology_NonExistent_999")
    assert res["status"] == "ok"
    items = res["data"].get("universities") or res["data"].get("results") or []
    assert items == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tuition_eur": -100.0},
        {"max_tuition_eur": float("nan")},
        {"max_tuition_eur": float("inf")},
        {"max_tuition_eur": True},
        {"max_results": 0},
        {"max_results": -2},
        {"max_results": True},
    ],
)
def test_search_universities_rejects_invalid_numeric_args(kwargs: dict) -> None:
    res = tl.search_universities(**kwargs)
    assert res["status"] == "error"
    assert res.get("error")


def test_get_admission_requirements_happy_path() -> None:
    res = tl.get_admission_requirements("TUM")
    assert res["status"] == "ok"
    data = res["data"]
    assert "min_gpa" in data
    assert "min_ielts" in data


@pytest.mark.parametrize("bad_uni", ["", "   ", "NonExistent University 404"])
def test_get_admission_requirements_rejects_unknown_or_empty(bad_uni: str) -> None:
    res = tl.get_admission_requirements(bad_uni)
    assert res["status"] == "error"
    assert res.get("error")


def test_check_eligibility_strong_candidate_is_eligible() -> None:
    res = tl.check_eligibility("TUM", gpa=3.9, ielts=8.0, annual_budget_eur=25000.0)
    assert res["status"] == "ok"
    assert res["data"].get("eligible") is True


def test_check_eligibility_low_gpa_is_not_eligible() -> None:
    res = tl.check_eligibility("TUM", gpa=1.5, ielts=8.0, annual_budget_eur=25000.0)
    assert res["status"] == "ok"
    assert res["data"].get("eligible") is False


def test_check_eligibility_low_ielts_is_not_eligible() -> None:
    res = tl.check_eligibility("TUM", gpa=3.9, ielts=4.5, annual_budget_eur=25000.0)
    assert res["status"] == "ok"
    assert res["data"].get("eligible") is False


def test_check_eligibility_insufficient_budget_is_not_eligible() -> None:
    res = tl.check_eligibility("TUM", gpa=3.9, ielts=8.0, annual_budget_eur=500.0)
    assert res["status"] == "ok"
    assert res["data"].get("eligible") is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"university": "Unknown Uni", "gpa": 3.5, "ielts": 7.0},
        {"university": "TUM", "gpa": -0.5, "ielts": 7.0},
        {"university": "TUM", "gpa": 4.5, "ielts": 7.0},
        {"university": "TUM", "gpa": float("nan"), "ielts": 7.0},
        {"university": "TUM", "gpa": True, "ielts": 7.0},
        {"university": "TUM", "gpa": 3.5, "ielts": 10.5},
        {"university": "TUM", "gpa": 3.5, "ielts": float("inf")},
        {"university": "TUM", "gpa": 3.5, "ielts": 7.0, "annual_budget_eur": -100.0},
    ],
)
def test_check_eligibility_rejects_invalid_inputs(kwargs: dict) -> None:
    res = tl.check_eligibility(**kwargs)
    assert res["status"] == "error"
    assert res.get("error")


@pytest.mark.parametrize("currency", ["EUR", "USD", "GBP"])
def test_estimate_total_cost_supports_target_currencies(currency: str) -> None:
    res = tl.estimate_total_cost("TUM", years=2, currency=currency)
    assert res["status"] == "ok"
    data = res["data"]
    assert data.get("currency") == currency
    total_keys = [k for k in data if "total" in k and isinstance(data[k], (int, float))]
    assert total_keys, f"Очікувалися числові поля total у відповіді: {data}"
    assert all(math.isfinite(data[k]) and data[k] > 0 for k in total_keys)


def test_estimate_total_cost_scholarship_reduces_total() -> None:
    base = tl.estimate_total_cost("TUM", years=2, scholarship_eur_per_year=0.0, currency="EUR")
    with_grant = tl.estimate_total_cost("TUM", years=2, scholarship_eur_per_year=2000.0, currency="EUR")

    assert base["status"] == "ok"
    assert with_grant["status"] == "ok"

    base_total = base["data"]["total_net_converted"]
    grant_total = with_grant["data"]["total_net_converted"]
    assert grant_total < base_total


def test_estimate_total_cost_100_percent_tuition_scholarship_is_valid() -> None:
    res = tl.estimate_total_cost("TUM", years=2, scholarship_tuition_pct=100.0, currency="EUR")
    assert res["status"] == "ok"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"university": "Unknown Uni", "years": 2},
        {"university": "TUM", "years": 0},
        {"university": "TUM", "years": -1},
        {"university": "TUM", "years": True},
        {"university": "TUM", "years": 2, "scholarship_tuition_pct": -10.0},
        {"university": "TUM", "years": 2, "scholarship_tuition_pct": 120.0},
        {"university": "TUM", "years": 2, "scholarship_eur_per_year": -500.0},
        {"university": "TUM", "years": 2, "scholarship_eur_per_year": float("nan")},
        {"university": "TUM", "years": 2, "currency": "BTC"},
    ],
)
def test_estimate_total_cost_rejects_invalid_inputs(kwargs: dict) -> None:
    res = tl.estimate_total_cost(**kwargs)
    assert res["status"] == "error"
    assert res.get("error")

