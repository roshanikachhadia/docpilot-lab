"""D09-T04: bounded analytics over the fictional ledger (closed schema).

Safety model (evidence/day09/sandbox_boundary.txt + analysis_requests.json):
  * A request is a DATA STRUCTURE validated BEFORE anything loads or runs:
    operation must be count|sum, group_by/measure/filter keys must be known
    columns, chart_type must be bar|table, title must be a string.
  * Arbitrary Python (expressions, imports, file paths, SQL text) can never
    name a column or operation, so it is rejected by validation - never by
    hoping execution is safe. There is no eval/exec path anywhere in here.
  * Data comes from a READ-ONLY COPY (mode=ro) of the fictional ledger,
    loaded as list-of-dicts; the pandas DataFrame (if pandas is installed)
    is an equivalent view, checked for identical counts and sums.
  * Money: Decimal quantized to 0.01, grouped per currency FIRST - one
    total per currency, never a cross-currency merge.

This module is the single source of truth: evidence/day09/analysis_requests.json
was produced by exercising exactly these functions.
"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import sql_assistant as sqla

ROOT = Path(__file__).resolve().parent
SOURCE_DB = ROOT / "data" / "docpilot_demo.sqlite"

# ---------------------------------------------------------------------------
# Schema constants (single source of truth for validation AND execution)
# ---------------------------------------------------------------------------
OPERATIONS = ("count", "sum")
CHART_TYPES = ("bar", "table")
COLUMNS = ("supplier", "currency", "amount", "invoice_number",
           "ledger_id", "created_at")
MEASURABLE = ("amount", "ledger_id")           # sum only over these
GROUPABLE = ("supplier", "currency", "invoice_number", "created_at")


class RequestError(ValueError):
    """Rejected request: `code` is stable, `detail` explains it."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def validate_request(request: dict) -> dict:
    """Reject anything not expressible in the closed schema. No execution.

    A Python expression like '__import__("os").system(...)' or a path like
    'C:/Users/.../secrets.txt' can never satisfy these rules: operation
    must be count|sum, group_by/measure/filter keys must be known columns,
    chart_type must be bar|table. Validation happens BEFORE any data load.
    """
    if not isinstance(request, dict):
        raise RequestError("BAD_REQUEST", "request must be a dict")
    allowed_keys = {"operation", "group_by", "measure", "filter",
                    "chart_type", "title"}
    unknown = set(request) - allowed_keys
    if unknown:
        raise RequestError("UNKNOWN_FIELD",
                           f"fields not in schema: {sorted(unknown)}")

    operation = request.get("operation")
    if operation not in OPERATIONS:
        raise RequestError("UNSUPPORTED_OPERATION",
                           f"operation must be one of {list(OPERATIONS)}, "
                           f"got {operation!r}")

    group_by = request.get("group_by")
    if group_by not in GROUPABLE:
        raise RequestError("UNKNOWN_COLUMN",
                           f"group_by must be a known column "
                           f"{list(GROUPABLE)}, got {group_by!r}")

    if operation == "sum":
        measure = request.get("measure")
        if measure not in MEASURABLE:
            raise RequestError(
                "UNKNOWN_COLUMN",
                f"sum needs a measurable column {list(MEASURABLE)}, "
                f"got {measure!r}")
        if measure == "amount" and group_by == "currency":
            pass    # per-currency totals are exactly right (kept separate)
    else:                                     # count
        if "measure" in request and request["measure"] not in COLUMNS:
            raise RequestError(
                "UNKNOWN_COLUMN",
                f"count measure must be a known column, "
                f"got {request['measure']!r}")

    chart_type = request.get("chart_type")
    if chart_type not in CHART_TYPES:
        raise RequestError("UNSUPPORTED_CHART",
                           f"chart_type must be one of {list(CHART_TYPES)}, "
                           f"got {chart_type!r}")

    filters = request.get("filter")
    if filters is not None:
        if not isinstance(filters, dict) or not filters:
            raise RequestError("BAD_FILTER", "filter must be a non-empty dict")
        for key, value in filters.items():
            if key not in COLUMNS:
                raise RequestError("UNKNOWN_COLUMN",
                                   f"filter column {key!r} unknown")
            if isinstance(value, str) and (
                    value != value.strip() or "\n" in value):
                raise RequestError("BAD_FILTER",
                                   "filter values must be trimmed strings")
            if not isinstance(value, (str, int)):
                raise RequestError("BAD_FILTER",
                                   f"filter value must be str/int, got "
                                   f"{type(value).__name__}")

    title = request.get("title", f"{operation} by {group_by}")
    if not isinstance(title, str) or not title.strip():
        raise RequestError("BAD_TITLE", "title must be a non-empty string")
    return {"operation": operation, "group_by": group_by,
            "measure": request.get("measure"),
            "filter": filters, "chart_type": chart_type,
            "title": title.strip()}


# ---------------------------------------------------------------------------
# Load the fictional ledger as a LIST OF DICTIONARIES (read-only copy), then
# the equivalent pandas DataFrame if pandas is installed (checked by the
# evidence generator: identical counts and sums).
# ---------------------------------------------------------------------------
def load_rows() -> list[dict]:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="d09_df_") as tmp:
        copy = sqla.copy_database(SOURCE_DB, Path(tmp) / "ledger_copy.sqlite")
        conn = sqla.connect_readonly(copy)
        try:
            columns = ("ledger_id", "supplier", "invoice_number",
                       "currency", "amount", "created_at")
            return [dict(zip(columns, row)) for row in conn.execute(
                f"SELECT {', '.join(columns)} FROM ledger "
                "ORDER BY ledger_id")]        # fixed column list, not input
        finally:
            conn.close()


def run_request(rows: list[dict], request: dict) -> dict:
    """Deterministic count/sum over list-of-dicts with Decimal precision.

    sum never crosses currencies: amounts are grouped by currency FIRST
    (the result carries one total per currency).
    """
    validated = validate_request(request)
    op, group_by = validated["operation"], validated["group_by"]
    filtered = rows
    for key, value in (validated["filter"] or {}).items():
        filtered = [r for r in filtered if r.get(key) == value]

    groups: dict[str, dict] = {}
    for row in filtered:
        bucket_key = str(row.get(group_by))
        bucket = groups.setdefault(bucket_key, {"count": 0,
                                                "currencies": {}})
        bucket["count"] += 1
        if op == "sum":
            amount = Decimal(str(row["amount"])).quantize(Decimal("0.01"))
            cur = row["currency"]
            per_cur = bucket["currencies"].setdefault(
                cur, {"total": Decimal("0.00"), "rows": 0})
            per_cur["total"] += amount
            per_cur["rows"] += 1

    labels = sorted(groups)
    if op == "count":
        values = [groups[k]["count"] for k in labels]
        unit = "records"
        per_currency = None
    else:
        # one value per group: the INR total (all fixture money is INR;
        # if other currencies appeared they'd be listed separately below,
        # never added into this number)
        values = [str(groups[k]["currencies"]
                      .get("INR", {"total": Decimal("0.00")})["total"])
                  for k in labels]
        unit = "INR (Decimal, 2dp)"
        per_currency = {
            k: {c: str(v["total"]) for c, v in sorted(g["currencies"].items())}
            for k, g in sorted(groups.items())
        }
    return {
        "validated_request": validated,
        "labels": labels,
        "values": values,
        "unit": unit,
        "source_row_count": len(filtered),
        "total_source_rows": len(rows),
        "currencies_kept_separate": per_currency,
        "chart_type": validated["chart_type"],
        "title": validated["title"],
    }
