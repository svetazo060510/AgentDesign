"""База університетів (mock-дані), курси валют і пошук вишів."""

from typing import Optional

# Фіксовані курси валют до 1 EUR (демонстраційні дані)
RATES_TO_EUR: dict[str, float] = {
    "EUR": 1.0,
    "USD": 1.08,
    "GBP": 0.85,
}
RATES_DATE = "2026-11-01"

SUPPORTED_COUNTRIES = ("DE", "NL", "UK", "PL", "CZ", "SK")
SUPPORTED_CURRENCIES = tuple(RATES_TO_EUR.keys())
SUPPORTED_DEGREES = ("bachelor", "master")

# mock-дані з ДЗ №1
# Валюти: tuition_per_year — у валюті `currency`; living_per_year і proof_of_funds — завжди в EUR.
UNIVERSITIES: list[dict] = [
    {
        "id": "TUM",
        "name": "Technical University of Munich",
        "aliases": ["TUM", "ТУ Мюнхен", "Мюнхенський технічний університет"],
        "country": "DE",
        "city": "Munich",
        "degrees": ["bachelor", "master"],
        "specialties": ["Computer Science", "AI", "Data Science", "Architecture", "Biotechnology"],
        "min_gpa": 3.2,
        "min_ielts": 6.5,
        "deadline": "2027-05-31",
        "tuition_per_year": 4000,
        "currency": "EUR",
        "living_per_year": 12000,
        "proof_of_funds": 11904,
    },
    {
        "id": "RWTH",
        "name": "RWTH Aachen University",
        "aliases": ["RWTH", "Aachen", "Аахен"],
        "country": "DE",
        "city": "Aachen",
        "degrees": ["bachelor", "master"],
        "specialties": ["Computer Science", "Mechanical Engineering", "Medicine", "Business Administration"],
        "min_gpa": 3.0,
        "min_ielts": 6.5,
        "deadline": "2027-03-01",
        "tuition_per_year": 600,
        "currency": "EUR",
        "living_per_year": 10800,
        "proof_of_funds": 11904,
    },
    {
        "id": "TUD",
        "name": "Delft University of Technology",
        "aliases": ["TU Delft", "TUD", "Delft", "Делфт"],
        "country": "NL",
        "city": "Delft",
        "degrees": ["bachelor", "master"],
        "specialties": ["Computer Science", "AI", "Architecture", "Industrial Design", "Aerospace"],
        "min_gpa": 3.3,
        "min_ielts": 7.0,
        "deadline": "2027-04-01",
        "tuition_per_year": 21500,
        "currency": "EUR",
        "living_per_year": 14400,
        "proof_of_funds": 14400,
    },
    {
        "id": "UVA",
        "name": "University of Amsterdam",
        "aliases": ["UvA", "UVA", "Amsterdam", "Амстердам"],
        "country": "NL",
        "city": "Amsterdam",
        "degrees": ["bachelor", "master"],
        "specialties": ["AI", "Psychology", "International Law", "Economics", "Business"],
        "min_gpa": 3.1,
        "min_ielts": 7.0,
        "deadline": "2027-05-01",
        "tuition_per_year": 18900,
        "currency": "EUR",
        "living_per_year": 15600,
        "proof_of_funds": 15000,
    },
    {
        "id": "EDIN",
        "name": "University of Edinburgh",
        "aliases": ["Edinburgh", "UoE", "Единбург"],
        "country": "UK",
        "city": "Edinburgh",
        "degrees": ["bachelor", "master"],
        "specialties": ["Computer Science", "AI", "Medicine", "Law", "International Relations"],
        "min_gpa": 3.4,
        "min_ielts": 7.0,
        "deadline": "2027-03-15",
        "tuition_per_year": 32000,
        "currency": "GBP",
        "living_per_year": 13500,
        "proof_of_funds": 12000,
    },
    {
        "id": "MAN",
        "name": "University of Manchester",
        "aliases": ["Manchester", "UoM", "Манчестер"],
        "country": "UK",
        "city": "Manchester",
        "degrees": ["bachelor", "master"],
        "specialties": ["Computer Science", "Finance", "Marketing", "Biology", "Engineering"],
        "min_gpa": 3.0,
        "min_ielts": 6.5,
        "deadline": "2027-06-30",
        "tuition_per_year": 27000,
        "currency": "GBP",
        "living_per_year": 12000,
        "proof_of_funds": 11500,
    },
    {
        "id": "UW",
        "name": "University of Warsaw",
        "aliases": ["UW", "Warsaw", "Варшава", "Варшавський університет"],
        "country": "PL",
        "city": "Warsaw",
        "degrees": ["bachelor", "master"],
        "specialties": ["Computer Science", "Economics", "International Relations", "Psychology", "Law"],
        "min_gpa": 2.7,
        "min_ielts": 6.0,
        "deadline": "2027-07-15",
        "tuition_per_year": 3800,
        "currency": "EUR",
        "living_per_year": 8400,
        "proof_of_funds": 7200,
    },
    {
        "id": "CUNI",
        "name": "Charles University",
        "aliases": ["CUNI", "Карлів університет", "Prague", "Прага"],
        "country": "CZ",
        "city": "Prague",
        "degrees": ["bachelor", "master"],
        "specialties": ["Medicine", "Computer Science", "Economics", "International Relations", "Law"],
        "min_gpa": 3.0,
        "min_ielts": 6.5,
        "deadline": "2027-04-30",
        "tuition_per_year": 6000,
        "currency": "EUR",
        "living_per_year": 9600,
        "proof_of_funds": 7500,
    },
    {
        "id": "UNIBA",
        "name": "Comenius University Bratislava",
        "aliases": ["UNIBA", "Коменського", "Bratislava", "Братислава"],
        "country": "SK",
        "city": "Bratislava",
        "degrees": ["bachelor", "master"],
        "specialties": ["Medicine", "Law", "Psychology", "Management", "Biology"],
        "min_gpa": 2.8,
        "min_ielts": 6.0,
        "deadline": "2027-05-15",
        "tuition_per_year": 4500,
        "currency": "EUR",
        "living_per_year": 8400,
        "proof_of_funds": 5000,
    },
]


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """Конвертує суму між підтримуваними валютами через базовий EUR."""
    amount_in_eur = amount / RATES_TO_EUR[from_currency]
    return round(amount_in_eur * RATES_TO_EUR[to_currency], 2)


def available_universities_hint() -> str:
    """Повертає перелік доступних вишів для підказки при доменній помилці."""
    return ", ".join(f"{u['id']} ({u['name']})" for u in UNIVERSITIES)


def find_university_candidates(query: str) -> list[dict]:
    """Повертає всі університети, що підходять під запит: спочатку точні, інакше часткові."""
    q = query.strip().lower()
    if not q:
        return []

    def names(uni: dict) -> list[str]:
        return [uni["id"], uni["name"], *uni["aliases"]]

    exact = [u for u in UNIVERSITIES if any(q == item.lower() for item in names(u))]
    if exact:
        return exact
    return [u for u in UNIVERSITIES if any(q in item.lower() for item in names(u))]


def resolve_university(query: str) -> tuple[Optional[dict], Optional[str]]:
    """Повертає (університет, None) або (None, текст_помилки)."""
    found = find_university_candidates(query)
    if len(found) == 1:
        return found[0], None
    if not found:
        return None, f"Університет '{query}' не знайдено. Доступні: {available_universities_hint()}."
    options = ", ".join(f"{u['id']} ({u['name']})" for u in found)
    return None, f"Назва '{query}' неоднозначна, підходять: {options}. Уточніть, який саме університет."