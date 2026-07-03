"""precio_m2 target engineering: derivation, null-handling, outlier flagging, and
optional quantile filtering for training data.

precio_m2 = mvalorventa / mareac. Both inputs are required to build this target, but
mvalorventa must never become a production model feature -- see
openspec/changes/add-metrocuadrado-knn-m2-pipeline/design.md decisions 5-7.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

# Realistic numeric ranges for Bogota bodega listings (COP for price, m^2 for areas).
# Values outside these ranges are flagged, never deleted.
NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "mvalorventa": (1_000_000, 100_000_000_000),
    "marea": (1, 100_000),
    "mareac": (1, 100_000),
    "precio_m2": (10_000, 100_000_000),
}


def _is_valid_positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def compute_precio_m2(mvalorventa: Any, mareac: Any) -> Optional[float]:
    """precio_m2 = mvalorventa / mareac. Returns None (never raises, never a fallback
    number) when either input is missing, zero, null, or non-numeric."""
    if not _is_valid_positive_number(mvalorventa):
        return None
    if not _is_valid_positive_number(mareac):
        return None
    return mvalorventa / mareac


def flag_outliers(document: dict[str, Any]) -> list[str]:
    """Field names in `document` whose value falls outside its configured realistic
    numeric range. Purely informational -- never mutates or drops the document."""
    flags = []
    for field_name, (low, high) in NUMERIC_RANGES.items():
        value = document.get(field_name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if value < low or value > high:
                flags.append(field_name)
    return flags


def enrich_document(document: dict[str, Any]) -> dict[str, Any]:
    """Compute precio_m2 and outlier flags for one listing document. Returns the
    fields that should be $set on the stored document; never mutates the input."""
    precio_m2 = compute_precio_m2(document.get("mvalorventa"), document.get("mareac"))
    outlier_fields = flag_outliers({**document, "precio_m2": precio_m2})
    return {
        "precio_m2": precio_m2,
        "is_outlier": bool(outlier_fields),
        "outlier_fields": outlier_fields,
    }


def apply_quantile_filter(
    rows: Iterable[dict[str, Any]],
    *,
    field: str = "precio_m2",
    lower_quantile: Optional[float] = None,
    upper_quantile: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Optionally drop rows whose `field` falls outside [lower_quantile, upper_quantile]
    of the *provided* rows. Training-time only -- never touches MongoDB."""
    rows = list(rows)
    if lower_quantile is None and upper_quantile is None:
        return rows

    import numpy as np

    values = np.array(
        [r[field] for r in rows if isinstance(r.get(field), (int, float))], dtype=float
    )
    if values.size == 0:
        return rows

    lower_bound = np.quantile(values, lower_quantile) if lower_quantile is not None else -np.inf
    upper_bound = np.quantile(values, upper_quantile) if upper_quantile is not None else np.inf

    return [
        r
        for r in rows
        if isinstance(r.get(field), (int, float)) and lower_bound <= r[field] <= upper_bound
    ]
