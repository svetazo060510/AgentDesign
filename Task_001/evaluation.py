"""Автоматична оцінка якості відповіді агента (0–4 бали) за еталоном GROUND_TRUTH."""

import re
from typing import Any

from data import GROUND_TRUTH

# Регулярний вираз для вилучення чисел із тексту (підтримує пробіли, коми й десяткову крапку)
_NUM_RE = re.compile(r"\d+(?:[\s\u00a0,]\d{3})*(?:\.\d+)?")


def _extract_numbers(text: str) -> list[float]:
    """Дістає всі числа з українського/англійського тексту (наприклад, '153 287.88' -> 153287.88)."""
    numbers: list[float] = []
    for match in _NUM_RE.findall(text):
        cleaned = match.replace(" ", "").replace("\u00a0", "").replace(",", "")
        try:
            numbers.append(float(cleaned))
        except ValueError:
            continue
    return numbers


def _has_close_number(numbers: list[float], target: float, tol_pct: float) -> bool:
    """Перевіряє, чи є серед чисел значення в межах ±tol_pct% від target."""
    if target == 0:
        return any(abs(n) < 1e-6 for n in numbers)
    tol = abs(target) * (tol_pct / 100.0)
    return any(abs(n - target) <= tol for n in numbers)


def score_answer(answer: str, ground_truth: dict[str, Any] = GROUND_TRUTH) -> dict[str, Any]:
    """
    Оцінює відповідь агента на контрольну задачу продажів 2025 року (0–4 бали):
    1) щомісячна виручка в межах ±1% (щонайменше 8 із 12 місяців або підсумок + ≥4 місяці);
    2) правильний місяць найбільшого MoM-зростання (2025-08 / серпень) разом зі значенням приросту (±1%);
    3) обидва аномальні місяці (2025-07 / липень і 2025-11 / листопад);
    4) усі 3 прогнозні значення Q1 2026 у межах ±5% від сирого або очищеного еталона.
    """
    text = answer or ""
    low = text.lower()
    nums = _extract_numbers(text)

    # 1. Щомісячна виручка (±1%)
    monthly_targets = list(ground_truth["monthly_revenue"].values())
    matched_months = sum(1 for val in monthly_targets if _has_close_number(nums, val, tol_pct=1.0))
    has_total = _has_close_number(nums, ground_truth["total_revenue_2025"], tol_pct=1.0)
    monthly_ok = matched_months >= 8 or (has_total and matched_months >= 4)

    # 2. Місяць найбільшого зростання (2025-08 / серпень) ТА його MoM-приріст у межах ±1%
    #    (одного згадування місяця замало: відповідь може згадати серпень у переліку)
    mentions_top_month = ("2025-08" in low) or ("серп" in low)
    top_mom_ok = mentions_top_month and _has_close_number(nums, ground_truth["top_mom_pct"], tol_pct=1.0)

    # 3. Обидва аномальні місяці (липень і листопад)
    has_july = ("2025-07" in low) or ("липн" in low) or ("липе" in low)
    has_nov = ("2025-11" in low) or ("листопад" in low)
    anomalies_ok = has_july and has_nov

    # 4. Прогноз на 3 місяці (±5% від сирого або очищеного еталона)
    raw_fc = ground_truth["forecast_q1_2026"]
    clean_fc = ground_truth["forecast_q1_2026_cleaned"]
    raw_ok = all(_has_close_number(nums, v, tol_pct=5.0) for v in raw_fc)
    clean_ok = all(_has_close_number(nums, v, tol_pct=5.0) for v in clean_fc)
    forecast_ok = raw_ok or clean_ok

    checks = {
        "monthly_revenue_ok": monthly_ok,
        "top_mom_ok": top_mom_ok,
        "anomalies_ok": anomalies_ok,
        "forecast_ok": forecast_ok,
    }
    score = sum(1 for ok in checks.values() if ok)

    return {
        "score": score,
        "max_score": 4,
        "matched_months": matched_months,
        "forecast_basis": "cleaned" if (clean_ok and not raw_ok) else ("raw" if raw_ok else "none"),
        "checks": checks,
    }