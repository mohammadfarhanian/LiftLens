"""Day-1 source schema and pre-contact feature availability contract.

No models are fitted here. This policy is the single source of truth for
training and inference features when those modules are added in later milestones.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from dataclasses import dataclass
from typing import Final

SOURCE_URL: Final[str] = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
SOURCE_PAGE: Final[str] = "https://archive.ics.uci.edu/dataset/222/bank+marketing"
DATASET_VARIANT: Final[str] = "bank-full.csv"  # Older full variant, not 10% sample
TARGET: Final[str] = "y"
EXPECTED_ROW_COUNT: Final[int] = 45_211  # Source documentation, checked when downloaded

EXPECTED_COLUMN_ORDER: Final[tuple[str, ...]] = (
    "age", "job", "marital", "education", "default", "balance", "housing",
    "loan", "contact", "day", "month", "duration", "campaign", "pdays",
    "previous", "poutcome", "y",
)


@dataclass(frozen=True)
class FeatureDecision:
    feature: str
    source_meaning: str
    observed_when: str
    allow_in_model: bool
    reason: str


# Source meanings are for bank-full.csv specifically. The prediction moment is
# immediately BEFORE the current outreach call, using only an existing bank
# customer record and history from earlier campaigns.
FEATURE_POLICY: Final[tuple[FeatureDecision, ...]] = (
    FeatureDecision("age", "customer age", "customer record before call", True,
                    "Known demographic attribute; validity depends on current CRM record"),
    FeatureDecision("job", "type of job", "customer record before call", True,
                    "Existing customer attribute; 'unknown' stays a legitimate category"),
    FeatureDecision("marital", "marital status", "customer record before call", True,
                    "Existing customer attribute, not an outcome of this call"),
    FeatureDecision("education", "education level", "customer record before call", True,
                    "Existing customer attribute; unknown is not missing outcome data"),
    FeatureDecision("default", "credit in default", "bank record before call", True,
                    "Existing bank status available before outreach, if operationally refreshed"),
    FeatureDecision("balance", "average yearly account balance", "bank record before call", True,
                    "Existing account information, subject to the bank's access rights"),
    FeatureDecision("housing", "housing loan status", "bank record before call", True,
                    "Existing loan information, not observed from the call"),
    FeatureDecision("loan", "personal loan status", "bank record before call", True,
                    "Existing loan information, not observed from the call"),
    FeatureDecision("contact", "last contact communication type", "current call metadata", False,
                    "Source records last contact type; not guaranteed known for proposed call"),
    FeatureDecision("day", "day of month of last contact", "current call metadata", False,
                    "Observed for current/last call, not necessarily at prospect selection"),
    FeatureDecision("month", "month of last contact", "current call metadata", False,
                    "Observed for current/last call, not necessarily at prospect selection"),
    FeatureDecision("duration", "duration of last contact in seconds", "during/after current call", False,
                    "Direct post-contact leakage: duration unavailable before the call"),
    FeatureDecision("campaign", "current campaign contacts including last contact", "during current campaign", False,
                    "Includes current contact; raw value is not guaranteed pre-call"),
    FeatureDecision("pdays", "days since previous-campaign contact (-1: none)", "previous campaign history", True,
                    "Computable at outreach time from prior history, if available; verify operationally"),
    FeatureDecision("previous", "contacts before current campaign", "previous campaign history", True,
                    "Historical count exists before current campaign, if history is available"),
    FeatureDecision("poutcome", "previous campaign outcome", "previous campaign history", True,
                    "Previous campaign result is historical, if stored before new outreach"),
)

APPROVED_FEATURES: Final[tuple[str, ...]] = tuple(
    decision.feature for decision in FEATURE_POLICY if decision.allow_in_model
)
EXCLUDED_FEATURES: Final[tuple[str, ...]] = tuple(
    decision.feature for decision in FEATURE_POLICY if not decision.allow_in_model
)


def feature_audit_rows() -> list[dict[str, str]]:
    """Return machine-readable feature decisions for reporting and later tests."""
    return [
        {
            "feature": row.feature,
            "source_meaning": row.source_meaning,
            "observed_when": row.observed_when,
            "allow_in_model": str(row.allow_in_model).lower(),
            "reason": row.reason,
        }
        for row in FEATURE_POLICY
    ]


def inspect_csv_bytes(data: bytes, *, expected_rows: int | None = EXPECTED_ROW_COUNT) -> dict:
    """Validate the selected official CSV variant and count outcomes.

    `expected_rows=None` is used only by tiny test fixtures. The acquisition
    script uses the exact full-dataset row-count expectation.
    """
    text = data.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=";")
    header = tuple(next(reader, ()))
    if header != EXPECTED_COLUMN_ORDER:
        raise ValueError(f"Incorrect UCI bank-full.csv header: {header!r}")
    count = 0
    outcomes: Counter[str] = Counter()
    for line_number, row in enumerate(reader, start=2):
        if len(row) != len(EXPECTED_COLUMN_ORDER):
            raise ValueError(f"CSV line {line_number}: expected 17 fields, found {len(row)}")
        outcome = row[-1]
        if outcome not in {"yes", "no"}:
            raise ValueError(f"CSV line {line_number}: invalid target {outcome!r}")
        outcomes[outcome] += 1
        count += 1
    if expected_rows is not None and count != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows; received {count}")
    if count == 0:
        raise ValueError("Dataset is empty")
    return {
        "variant": DATASET_VARIANT,
        "row_count": count,
        "column_count": len(header),
        "positive_count": outcomes["yes"],
        "negative_count": outcomes["no"],
        "positive_prevalence": round(outcomes["yes"] / count, 8),
        "columns": list(header),
    }
