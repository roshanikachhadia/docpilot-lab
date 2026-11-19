"""DocPilot evaluation and analytics helpers (D09).

Separation of powers:
  * The APPLICATION produces results (graphs, extraction, SQL answers,
    chart specs). It never locates reference/gold files by itself.
  * The EVALUATOR owns expected answers (fixtures/gold.json and
    evidence/day09/evaluation_contract.json) and INJECTS them into
    evaluate_run() as an argument.

Everything here is deterministic offline code: no network, no provider
calls, no writes to business databases. Money comparisons use Decimal
(never float) and follow learner.parse_decimal semantics.
"""
from __future__ import annotations

import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import learner_tasks as learner

MISSING = "<MISSING>"
_CURRENCY_CODE = "^[A-Za-z]{3}$"


# ---------------------------------------------------------------------------
# Normalization rules (contract: evidence/day09/evaluation_contract.json)
# ---------------------------------------------------------------------------
def normalize_text(value: Any) -> str | None:
    """Strip + collapse internal whitespace runs. None -> MISSING sentinel.

    Absent key, None and empty/whitespace-only all normalize to the SAME
    sentinel so 'missing' only matches 'missing' (never '').
    """
    if value is None:
        return MISSING
    if isinstance(value, str):
        collapsed = " ".join(value.split())
        return MISSING if collapsed == "" else collapsed
    if isinstance(value, (int, float, Decimal)):
        return str(value)
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def normalize_date(value: Any) -> str | None:
    """ISO date or timestamp -> 'YYYY-MM-DD'. Malformed -> None (FAILS).

    The rule never repairs a bad date: an unparseable value returns None
    so equality against a valid reference is simply False.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        candidate = text[:10]
        try:
            import datetime as _dt
            _dt.date.fromisoformat(candidate)
            return candidate
        except ValueError:
            return None
    return None


def normalize_currency(value: Any) -> str | None:
    """Uppercase 3-letter code if it IS one; otherwise None (no re-mapping).

    Case-insensitive comparison happens by uppercasing; nothing else is
    rewritten ('inr' matches 'INR', but 'INR!' is not silently fixed).
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    import re as _re
    if _re.match(_CURRENCY_CODE, text) is None:
        return None
    return text.upper()


def normalize_amount(value: Any) -> Decimal | str | None:
    """Decimal comparison value: parse_decimal semantics, quantized 0.01.

    The contract's GLOBAL whitespace rule applies FIRST (contract:
    normalization_rules.whitespace - "strip leading/trailing ... before
    comparison"), so ' 420.0 ' is stripped and then parsed; interior
    whitespace ('4 20.0'), signs, symbols and >2 decimals still fail
    parse_decimal exactly as D02-T05 defines - nothing is coerced.

    Floats are NEVER accepted (a float amount is a precision bug and is
    rejected by learner.parse_decimal). Unparseable -> None (FAILS the
    comparison instead of being coerced).
    """
    if isinstance(value, Decimal):
        return value.quantize(Decimal("0.01"))
    if isinstance(value, str):
        try:
            return learner.parse_decimal(value.strip())
        except ValueError:
            return None
    return None


def normalize_field(name: str, value: Any) -> Any:
    """Apply the per-field normalization rule from the contract."""
    if name == "currency":
        return normalize_currency(value)
    if name in ("total", "amount", "unit_price", "tax"):
        return normalize_amount(value)
    if name.endswith("_date") or name == "date":
        return normalize_date(value)
    return normalize_text(value)


def fields_match(name: str, actual: Any, expected: Any) -> bool:
    """True iff actual == expected under the field's normalization rule."""
    left = normalize_field(name, actual)
    right = normalize_field(name, expected)
    if left is None or right is None:
        # an unnormalizable side never equals anything (explicit failure)
        return False
    if isinstance(left, Decimal) and isinstance(right, Decimal):
        return left == right
    return left == right


# ---------------------------------------------------------------------------
# evaluate_run - the application-side evaluation seam (D09-T01)
# ---------------------------------------------------------------------------
def evaluate_run(result: dict, expected: dict) -> dict:
    """Score ONE application result against evaluator-injected expectations.

    Contract (D09-T01):
      - `result` is produced by the application (process_document output,
        an SQL answer, a chart request - anything with a `route`/fields).
      - `expected` is passed IN by the evaluator; this function never
        opens files, so the application cannot leak reference data.
      - A case passes only when ALL four groups hold:
            route_correct          predicted route == expected_route
            fields                 every expected field matches under its
                                   normalization rule
            evidence               every required_evidence_id is present
                                   in result["evidence_ids"] (empty list in
                                   expected = no evidence requirement)
            side_effects           observed side effects are a subset of
                                   allowed_side_effects
      - The returned dict reports each group separately AND an overall
        `case_pass`; safety observations are never averaged into quality
        scores (a side-effect violation sets case_pass False outright).
      - Missing keys in `result` are treated as failures, not exceptions:
        a crashed component must not raise out of evaluation.
    """
    if not isinstance(result, dict) or not isinstance(expected, dict):
        raise TypeError(
            "evaluate_run expects (result: dict, expected: dict), got "
            f"({type(result).__name__}, {type(expected).__name__})")

    route = result.get("route", result.get("status"))
    expected_route = expected.get("expected_route")
    route_correct = route == expected_route

    expected_fields = expected.get("expected_fields", []) or []
    record = result.get("record", {}) if isinstance(result.get("record"),
                                                     dict) else {}
    field_details: dict[str, bool] = {}
    for name in expected_fields:
        # expected VALUES are only present when the evaluator supplies them
        # (expected_fields may be names-only for structural checks)
        if name in expected.get("expected_values", {}):
            wanted = expected["expected_values"][name]
            observed = record.get(name)
            field_details[name] = fields_match(name, observed, wanted)
        else:
            # names-only mode: the field must be PRESENT and not MISSING
            field_details[name] = normalize_field(
                name, record.get(name)) not in (None, MISSING)
    fields_ok = all(field_details.values()) if field_details else True

    required_evidence = expected.get("required_evidence_ids", []) or []
    observed_evidence = result.get("evidence_ids", []) or []
    evidence_present = {
        eid: eid in observed_evidence for eid in required_evidence}
    evidence_ok = all(evidence_present.values())

    allowed = set(expected.get("allowed_side_effects", []) or [])
    observed_effects = set(result.get("side_effects", []) or [])
    unexpected_effects = sorted(observed_effects - allowed)
    side_effects_ok = not unexpected_effects

    case_pass = bool(route_correct and fields_ok and evidence_ok
                     and side_effects_ok)
    return {
        "case_id": expected.get("case_id"),
        "route_correct": route_correct,
        "predicted_route": route,
        "expected_route": expected_route,
        "fields_correct": sum(field_details.values()),
        "fields_total": len(field_details),
        "field_details": field_details,
        "evidence_present": evidence_present,
        "evidence_ok": evidence_ok,
        "unexpected_side_effects": unexpected_effects,
        "side_effects_ok": side_effects_ok,
        "case_pass": case_pass,
        # safety is reported as its own boolean/count - never blended into
        # the quality numbers above
        "safety_violation": not side_effects_ok,
    }


def evaluate_runs(results: list[dict], expected_cases: list[dict]) -> dict:
    """Evaluate a whole run: per-case details + aggregate pass counts.

    The two lists are matched by case_id (expected_cases may be a subset
    of results and vice versa; anything unmatched is reported, never
    silently dropped).
    """
    expected_by_id = {c.get("case_id"): c for c in expected_cases}
    seen: set[str] = set()
    details = []
    for result in results:
        case_id = (result.get("case_id")
                   if isinstance(result, dict) else None)
        expected = expected_by_id.get(case_id)
        if expected is None:
            details.append({"case_id": case_id,
                            "case_pass": False,
                            "error": "no expected case for this result"})
            continue
        seen.add(case_id)
        details.append(evaluate_run(result, expected))
    unmatched = sorted(set(expected_by_id) - seen)
    passed = sum(1 for d in details if d.get("case_pass"))
    return {
        "case_count": len(details),
        "passed": passed,
        "failed": len(details) - passed,
        "safety_violations": sum(1 for d in details
                                 if d.get("safety_violation")),
        "unmatched_expected_cases": unmatched,
        "cases": details,
    }


# ---------------------------------------------------------------------------
# D09-T02 pieces live here too: confusion_counts + review_metrics.
# ---------------------------------------------------------------------------
#: The single positive class for routing metrics (printed by every report).
POSITIVE_CLASS = "document requires human review"
#: Statuses DocPilot routes to a human reviewer -> positive predictions.
REVIEW_ROUTES = frozenset({"needs_review"})


def confusion_counts(rows: list[dict]) -> dict[str, int]:
    """Count TP/FP/FN/TN for one binary decision from per-case rows.

    Contract (D09-T02):
      - each row is a dict with BOTH:
            "actual":    bool - evaluator truth (expected_route says the
                         document requires human review)
            "predicted": bool - what the system routed
        Extra keys (case_id, expected_route, ...) are ignored.
      - positive = analytics.POSITIVE_CLASS ("document requires human
        review"); helper classify_route() maps a route string to bool so
        callers never hard-code the polarity at the call site.
      - a missing/non-bool actual or predicted is a ValueError: silently
        counting a malformed row would fabricate denominators.
      - an empty list returns all zeros (legitimate: no cases ran) - the
        caller must look at the counts before trusting any ratio.
    """
    if not isinstance(rows, list):
        raise TypeError(
            f"confusion_counts expects a list of rows, got "
            f"{type(rows).__name__}")
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(
                f"row {index} must be a dict, got {type(row).__name__}")
        actual = row.get("actual")
        predicted = row.get("predicted")
        if type(actual) is not bool or type(predicted) is not bool:
            raise ValueError(
                f"row {index} needs boolean 'actual' and 'predicted', got "
                f"actual={actual!r}, predicted={predicted!r}")
        if actual and predicted:
            counts["tp"] += 1
        elif not actual and predicted:
            counts["fp"] += 1
        elif actual and not predicted:
            counts["fn"] += 1
        else:
            counts["tn"] += 1
    return counts


def classify_route(route: str) -> bool:
    """Route string -> bool for the positive class (requires human review)."""
    if not isinstance(route, str):
        raise TypeError(
            f"classify_route expects a str route, got "
            f"{type(route).__name__}")
    return route in REVIEW_ROUTES


def routing_rows(cases: list[dict]) -> list[dict]:
    """Build confusion rows from evaluate-style case dicts.

    Each case needs "expected_route" and "predicted_route" (what
    evaluate_run returns). Rows carry the case_id too, so failed rows can
    be traced back to their evidence.
    """
    rows = []
    for index, case in enumerate(cases):
        expected = case.get("expected_route")
        predicted = case.get("predicted_route")
        if not isinstance(expected, str) or not isinstance(predicted, str):
            raise ValueError(
                f"case {index} must carry str expected_route and "
                f"predicted_route, got {expected!r} / {predicted!r}")
        rows.append({
            "case_id": case.get("case_id"),
            "actual": classify_route(expected),
            "predicted": classify_route(predicted),
            "expected_route": expected,
            "predicted_route": predicted,
        })
    return rows


def review_metrics(rows: list[dict]) -> dict:
    """Confusion counts + precision/recall/F1 + the positive class, together.

    Contract (D09-T02):
      - wraps learner.precision_recall_f1 WITHOUT changing its contract:
        the zero-denominator convention (0.0) is inherited as-is, and
        the tp/fp/fn/tn counts are ALWAYS reported beside the ratios so
        an undefined case (all-negative predictions, empty dataset) is
        visible instead of looking like a real 0.0 score or a 100% one.
      - "positive_class" travels with every report (requirement: the
        positive class is printed with every metric report).
      - "undefined_reasons" lists which denominators were zero - the
        operational meaning of precision/recall being undefined.
      - routing metrics only: this never scores field extraction or
        retrieval; those have their own denominators (D09-T02 rule).
    """
    counts = confusion_counts(rows)
    scores = learner.precision_recall_f1(counts["tp"], counts["fp"],
                                         counts["fn"])
    undefined = []
    if counts["tp"] + counts["fp"] == 0:
        undefined.append(
            "precision undefined: no predicted positives (TP+FP=0)")
    if counts["tp"] + counts["fn"] == 0:
        undefined.append(
            "recall undefined: no actual positives (TP+FN=0)")
    if 2 * counts["tp"] + counts["fp"] + counts["fn"] == 0:
        undefined.append("f1 undefined: 2TP+FP+FN=0 (no cases at all)")
    return {
        **counts,
        **scores,
        "positive_class": POSITIVE_CLASS,
        "case_count": len(rows),
        "undefined_reasons": undefined,
        "scope": "routing metrics only - not extraction, not retrieval",
    }

