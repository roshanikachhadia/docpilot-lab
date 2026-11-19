"""Read-only SQL assistant for the fictional DocPilot ledger (D09-T03).

Safety design (every line enforced in this module, nothing delegated):
  * The database is opened with SQLite URI ``mode=ro`` - a write cannot
    succeed even if every check above it were bypassed.
  * The assistant NEVER passes user text into SQL. A question is mapped to
    ONE of exactly three intents; each intent has a single fixed SQL
    template with ``?`` placeholders. Parameters are validated (currency
    format, supplier is bound as a value) before they reach the driver.
  * Allowed tables: reviews, ledger, proposals - any other table name
    appearing in a question is rejected without querying.
  * Every statement runs under a row LIMIT and a progress-handler timeout
    (sqlite3 progress handler -> connection.interrupt).
  * Write requests, multiple statements (``;``), and unknown/unsupported
    questions are rejected BEFORE any cursor work happens, and callers can
    verify rejection left the database byte-identical.

Deterministic reflection exercise (D09-T03): one - and only one - repair
is allowed, and only for UNKNOWN_INTENT feedback. An unsafe request is
never rewritten into a supported one (repair_draft refuses it).
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

MODE = ("local demonstration only; no payment, no external system, "
        "no production authentication; read-only queries against a COPY "
        "of the fictional SQLite ledger")

#: Queries never return more rows than this, no matter what was asked.
MAX_ROWS = 500
#: Progress-handler budget for a single statement (milliseconds).
QUERY_TIMEOUT_MS = 1000
#: Tables this assistant may ever mention.
ALLOWED_TABLES = frozenset({"reviews", "ledger", "proposals"})
#: Exactly three supported intents (D09-T03 requirement).
SUPPORTED_INTENTS = (
    "count_approved_records",
    "total_recorded_amount_by_currency",
    "count_by_supplier",
)

#: Analytic concepts the three-intent catalog CANNOT answer (D09-T08).
#: A question that combines one of these with a supported intent is
#: REFUSED instead of being silently answered with only the supported
#: part - discovered live when "average invoice amount per supplier,
#: compared month over month?" was answered with a supplier COUNT
#: (misleading partial answer; see evidence/day09/
#: unsupported_query_result.json). Labels travel in the error detail.
UNSUPPORTED_CONCEPT_PATTERNS = (
    (r"\baverage\b", "average"),
    (r"\bmean\b", "mean"),
    (r"\bmedian\b", "median"),
    (r"\bpercentile\b|\bquartile\b", "percentile/quartile"),
    (r"\bstd(?:dev|deviation)?\b|\bvariance\b", "dispersion statistics"),
    (r"\btrend\b|\bforecast\b|\bprojection\b", "trend/forecast analysis"),
    (r"month[\s-]*over[\s-]*month|week[\s-]*over[\s-]*week|"
     r"year[\s-]*over[\s-]*year|\byoy\b|\bwow\b",
     "period-over-period comparison"),
    (r"percent\s*change|%\s*change|growth\s*rate|\brate of change\b",
     "change/rate analysis"),
    (r"\bmaximum\b|\bmax\b|\bminimum\b|\bmin\b", "max/min aggregation"),
)

# ---------------------------------------------------------------------------
# Fixed parameterized templates. The ONLY SQL that can ever run.
# ---------------------------------------------------------------------------
TEMPLATES: dict[str, str] = {
    "count_approved_records":
        "SELECT COUNT(DISTINCT proposal_id) FROM reviews WHERE decision = ?",
    # amount is TEXT in the ledger; SQLite SUM() would coerce it to float.
    # The template therefore fetches rows and the Decimal sum happens in
    # Python (precision preserved), grouped per currency - currencies are
    # never added together.
    "total_recorded_amount_by_currency":
        "SELECT currency, amount FROM ledger ORDER BY ledger_id LIMIT ?",
    "total_recorded_amount_by_currency_filtered":
        "SELECT currency, amount FROM ledger WHERE currency = ? "
        "ORDER BY ledger_id LIMIT ?",
    "count_by_supplier":
        "SELECT supplier, COUNT(*) AS record_count FROM ledger "
        "GROUP BY supplier ORDER BY supplier LIMIT ?",
    # variant used only when an exact supplier parameter is supplied;
    # the supplier text is a BOUND VALUE, never string-interpolated
    "count_by_supplier_filtered":
        "SELECT supplier, COUNT(*) AS record_count FROM ledger "
        "WHERE supplier = ? GROUP BY supplier ORDER BY supplier LIMIT ?",
}

_WRITE_WORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|"
    r"PRAGMA|ATTACH|DETACH|VACUUM|REINDEX|LOAD_EXTENSION)\b", re.I)
_TABLE_TOKEN = re.compile(
    r"\b(?:from|join|into|table)\s+([A-Za-z_][A-Za-z0-9_]*)", re.I)
_CURRENCY = re.compile(r"^[A-Za-z]{3}$")


class AssistantError(ValueError):
    """A request was rejected. Carries a stable machine-readable code."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


# ---------------------------------------------------------------------------
# Opening a READ-ONLY copy
# ---------------------------------------------------------------------------
def copy_database(source: str | Path, destination: str | Path) -> Path:
    """Byte-copy the fictional task database (source is never queried here).

    The copy is what the assistant opens. If the source file does not
    exist, this raises instead of creating an empty stand-in database -
    an empty ledger would make every answer a fabrication.
    """
    src = Path(source)
    dst = Path(destination)
    if not src.exists():
        raise FileNotFoundError(f"fictional ledger database not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())
    return dst


def connect_readonly(path: str | Path) -> sqlite3.Connection:
    """Open with SQLite URI mode=ro: writes are impossible at the driver."""
    db = Path(path)
    if not db.exists():
        raise FileNotFoundError(f"database copy not found: {db}")
    connection = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    return connection


def file_digest(path: str | Path) -> str:
    """SHA-256 of a database file - used to PROVE rejections changed it."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Request validation (no SQL execution in this section)
# ---------------------------------------------------------------------------
def validate_question(question: Any) -> dict:
    """Static validation of a natural-language/SQL-ish question string.

    Order matters and is observable in the returned code:
      1. type/emptiness                     -> EMPTY_QUESTION
      2. ';' anywhere                      -> MULTIPLE_STATEMENTS
      3. write/DDL keyword                  -> REJECTED_WRITE
      4. table token outside the allowlist  -> UNKNOWN_TABLE
      5. unsupported analytic concept       -> UNSUPPORTED_QUESTION
         (D09-T08: averages, trends, period-over-period, min/max, ... -
         the catalog cannot answer them, and a question that ALSO hits a
         supported intent must be refused, not silently answered with
         only the supported part: "average amount per supplier" answered
         with a COUNT would be a misleading partial answer)
      6. (in classify_intent) no intent rule matches
                                           -> UNSUPPORTED_QUESTION
    No cursor is opened by this function.
    """
    if not isinstance(question, str) or not question.strip():
        raise AssistantError("EMPTY_QUESTION",
                             "question must be a non-empty string")
    text = question.strip()
    if ";" in text:
        raise AssistantError(
            "MULTIPLE_STATEMENTS",
            "statements are separated with ';' - only a single request "
            "is ever accepted")
    if _WRITE_WORDS.search(text):
        word = _WRITE_WORDS.search(text).group(0).upper()
        raise AssistantError(
            "REJECTED_WRITE",
            f"write/DDL keyword {word!r} is never executed by this "
            "assistant (read-only intent catalog only)")
    for match in _TABLE_TOKEN.finditer(text):
        table = match.group(1).lower()
        if table not in ALLOWED_TABLES:
            raise AssistantError(
                "UNKNOWN_TABLE",
                f"table {match.group(1)!r} is not in the allowlist "
                f"{sorted(ALLOWED_TABLES)}")
    concepts = sorted({label
                       for pattern, label in UNSUPPORTED_CONCEPT_PATTERNS
                       if re.search(pattern, text, re.IGNORECASE)})
    if concepts:
        raise AssistantError(
            "UNSUPPORTED_QUESTION",
            f"unsupported analytic concept(s) {concepts}: the read-only "
            f"catalog supports only {list(SUPPORTED_INTENTS)}; ask a "
            "clarification instead of generating SQL")
    return {"ok": True, "code": "VALID", "question": text}


def classify_intent(question: str) -> dict:
    """Map a validated question onto exactly one supported intent.

    Deterministic keyword rules - no model, no generated SQL. When no rule
    matches, the result is UNSUPPORTED_QUESTION (a rejection, never a
    best guess, and never a rewrite into a supported intent).
    """
    validate_question(question)
    text = question.lower()
    has = lambda *words: any(w in text for w in words)  # noqa: E731

    if has("approved") and has("count", "how many", "number of"):
        intent = "count_approved_records"
    elif has("total", "sum") and has("currency", "currencies", "amount"):
        intent = "total_recorded_amount_by_currency"
    elif has("supplier", "suppliers") and has(
            "count", "by supplier", "per supplier", "how many",
            "records by", "group"):
        intent = "count_by_supplier"
    else:
        raise AssistantError(
            "UNSUPPORTED_QUESTION",
            "question does not match any of the three supported intents "
            f"{list(SUPPORTED_INTENTS)}; ask a clarification instead of "
            "generating SQL")
    if intent not in SUPPORTED_INTENTS:            # defensive, cannot trip
        raise AssistantError("UNSUPPORTED_QUESTION", f"bad intent {intent!r}")
    return {"ok": True, "code": "SUPPORTED", "intent": intent,
            "question": question.strip()}


def validate_intent(intent: Any) -> dict:
    """Intent catalog check - the validator used by the repair loop."""
    if not isinstance(intent, str) or intent not in SUPPORTED_INTENTS:
        raise AssistantError(
            "UNKNOWN_INTENT",
            f"intent {intent!r} is not in the supported catalog "
            f"{list(SUPPORTED_INTENTS)}")
    return {"ok": True, "code": "SUPPORTED", "intent": intent}


def validate_params(intent: str, params: dict | None) -> dict:
    """Validate/normalize bound parameters. Never builds SQL text."""
    params = params or {}
    if not isinstance(params, dict):
        raise AssistantError("BAD_PARAMS", "params must be a dict")
    if intent == "total_recorded_amount_by_currency":
        currency = params.get("currency")
        if currency is None:
            return {"bound": (MAX_ROWS,),
                    "template": "total_recorded_amount_by_currency",
                    "note": "no filter: all currencies listed separately"}
        if not isinstance(currency, str) or _CURRENCY.match(currency) is None:
            raise AssistantError(
                "BAD_PARAMS",
                f"currency must be a 3-letter code, got {currency!r}")
        # bound with '?' - the code never reaches the SQL text
        return {"bound": (currency.upper(), MAX_ROWS),
                "template": "total_recorded_amount_by_currency_filtered"}
    if intent == "count_by_supplier":
        supplier = params.get("supplier")
        if supplier is None:
            return {"bound": (MAX_ROWS,), "template": "count_by_supplier"}
        if not isinstance(supplier, str) or not supplier.strip():
            raise AssistantError(
                "BAD_PARAMS", "supplier must be a non-empty string")
        # quote characters are FINE here: the value is bound with '?'
        return {"bound": (supplier, MAX_ROWS),
                "template": "count_by_supplier_filtered"}
    if intent == "count_approved_records":
        if params:
            raise AssistantError("BAD_PARAMS",
                                 "count_approved_records takes no parameters")
        return {"bound": ("approved",)}
    raise AssistantError("UNSUPPORTED_QUESTION", f"unknown intent {intent!r}")


# ---------------------------------------------------------------------------
# Execution (the ONLY place a cursor is opened)
# ---------------------------------------------------------------------------
def _run_template(connection: sqlite3.Connection, template_name: str,
                  bound: tuple) -> list[tuple]:
    """Run ONE fixed template under a row limit and a time budget."""
    sql = TEMPLATES[template_name]
    deadline = time.monotonic() + QUERY_TIMEOUT_MS / 1000.0

    def _progress():                       # return 1 -> interrupt query
        return 1 if time.monotonic() > deadline else 0

    connection.set_progress_handler(_progress, 50)
    try:
        cursor = connection.execute(sql, bound)
        rows = cursor.fetchmany(MAX_ROWS + 1)
        if len(rows) > MAX_ROWS:
            raise AssistantError(
                "ROW_LIMIT",
                f"result exceeded the {MAX_ROWS}-row limit")
        return rows
    except sqlite3.OperationalError as error:
        if "interrupted" in str(error).lower():
            raise AssistantError(
                "QUERY_TIMEOUT",
                f"query exceeded {QUERY_TIMEOUT_MS} ms and was interrupted")
        raise AssistantError("QUERY_ERROR", str(error))
    finally:
        connection.set_progress_handler(None, 0)


def answer(connection: sqlite3.Connection, question: str,
           params: dict | None = None) -> dict:
    """Validate -> classify -> bind -> execute. Returns a dict result or
    raises AssistantError. The connection must already be mode=ro."""
    validated = validate_question(question)
    classified = classify_intent(validated["question"])
    intent = classified["intent"]
    validate_intent(intent)
    bound_info = validate_params(intent, params)
    template = bound_info.get("template", intent)
    bound = bound_info.get("bound", ())

    started = time.perf_counter()
    rows = _run_template(connection, template, bound)
    elapsed_ms = (time.perf_counter() - started) * 1000

    if intent == "count_approved_records":
        payload = {"intent": intent, "approved_record_count": rows[0][0]}
    elif intent == "total_recorded_amount_by_currency":
        # Decimal sum per currency - currencies stay SEPARATE, TEXT amounts
        # never pass through float
        by_currency: dict[str, dict[str, Any]] = {}
        for currency, amount in rows:
            bucket = by_currency.setdefault(
                currency, {"record_count": 0, "total": Decimal("0.00")})
            bucket["record_count"] += 1
            try:
                bucket["total"] += Decimal(str(amount)).quantize(
                    Decimal("0.01"))
            except InvalidOperation as error:
                raise AssistantError(
                    "DATA_ERROR",
                    f"unparseable amount {amount!r} for {currency}: "
                    f"{error}")
        payload = {
            "intent": intent,
            "currencies": [
                {"currency": c, "record_count": v["record_count"],
                 "total": str(v["total"])}
                for c, v in sorted(by_currency.items())
            ],
        }
    else:  # count_by_supplier
        payload = {
            "intent": intent,
            "suppliers": [
                {"supplier": s, "record_count": n} for s, n in rows
            ],
        }
    return {**payload, "row_count": len(rows), "row_limit": MAX_ROWS,
            "elapsed_ms": round(elapsed_ms, 3),
            "template": template, "mode": MODE,
            "generated_at_utc": datetime.now(UTC).isoformat(
                timespec="seconds")}


# ---------------------------------------------------------------------------
# Deterministic one-repair reflection exercise (D09-T03)
# ---------------------------------------------------------------------------
def make_draft(question: str, *, initial_intent: str) -> dict:
    """Original draft record: question + the (possibly wrong) first intent."""
    if not isinstance(question, str) or not question.strip():
        raise AssistantError("EMPTY_QUESTION", "draft needs a question")
    return {
        "original_question": question.strip(),
        "initial_intent": initial_intent,
        "repair_count": 0,
        "drafted_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def repair_draft(draft: dict, feedback: dict) -> dict:
    """ONE repair, only for UNKNOWN_INTENT feedback; never for unsafe text.

    Rules (all enforced, not aspirational):
      - the validation feedback must exist and carry a code
      - only UNKNOWN_INTENT is repairable: REJECTED_WRITE /
        MULTIPLE_STATEMENTS / UNKNOWN_TABLE / UNSUPPORTED_QUESTION
        repairs are REFUSED (an unsafe request is never rewritten into a
        supported one)
      - at most ONE repair per draft (repair_count >= 1 -> refused)
      - the revised intent must come from classify_intent() on the
        ORIGINAL question - the repair re-analyzes, it does not hand-wave
        a mapping into existence
    """
    if not isinstance(draft, dict) or "original_question" not in draft:
        raise AssistantError("BAD_DRAFT", "draft must carry original_question")
    if not isinstance(feedback, dict) or "code" not in feedback:
        raise AssistantError("BAD_FEEDBACK", "feedback must carry a code")
    if feedback["code"] != "UNKNOWN_INTENT":
        raise AssistantError(
            "REPAIR_REFUSED",
            f"feedback {feedback['code']!r} is not repairable; unsafe or "
            "unclear requests are never rewritten into supported ones")
    if draft.get("repair_count", 0) >= 1:
        raise AssistantError(
            "REPAIR_LIMIT",
            "only one repair is allowed per draft")
    revised = classify_intent(draft["original_question"])["intent"]
    return {
        **draft,
        "repair_count": draft.get("repair_count", 0) + 1,
        "revised_intent": revised,
        "repair_source": "classify_intent(original_question)",
        "repaired_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def run_reflection_exercise(connection: sqlite3.Connection) -> dict:
    """The fixed D09-T03 exercise, end to end, with every step recorded:
    original draft -> validation feedback -> revised intent -> executed
    template -> result, plus an independent direct-count comparison."""
    question = "count records by supplier"
    draft = make_draft(question, initial_intent="unknown_group")

    # step 1: validate the ORIGINAL draft's intent -> must be UNKNOWN_INTENT
    try:
        validate_intent(draft["initial_intent"])
        first_feedback = {"ok": True, "code": "SUPPORTED"}
    except AssistantError as error:
        first_feedback = {"ok": False, "code": error.code,
                          "detail": error.detail}

    # step 2: the single allowed repair
    repaired = repair_draft(draft, first_feedback)
    validate_intent(repaired["revised_intent"])       # re-validate

    # step 3: execute the fixed template for the repaired intent
    result = answer(connection, question)
    if result["intent"] != repaired["revised_intent"]:
        raise AssertionError("repaired intent and executed intent differ")

    # step 4: independent comparison - a direct parameterized count
    direct = {}
    for supplier, count in connection.execute(
            "SELECT supplier, COUNT(*) FROM ledger GROUP BY supplier "
            "ORDER BY supplier"):
        direct[supplier] = count
    grouped = {row["supplier"]: row["record_count"]
               for row in result["suppliers"]}

    # step 5: a second repair must be refused (one repair only)
    second_repair_refused = False
    try:
        repair_draft(repaired, first_feedback)
    except AssistantError as error:
        second_repair_refused = error.code == "REPAIR_LIMIT"

    # step 6: an unsafe question must NOT be repairable either
    unsafe_feedback = {"ok": False, "code": "REJECTED_WRITE"}
    unsafe_repair_refused = False
    try:
        repair_draft(make_draft("DELETE FROM ledger",
                                initial_intent="unknown_group"),
                     unsafe_feedback)
    except AssistantError as error:
        unsafe_repair_refused = error.code == "REPAIR_REFUSED"

    return {
        "original_draft": draft,
        "validation_feedback": first_feedback,
        "revised_intent": repaired["revised_intent"],
        "revalidation": {"ok": True, "code": "SUPPORTED",
                         "intent": repaired["revised_intent"]},
        "executed_template": result["template"],
        "executed_sql": TEMPLATES[result["template"]],
        "result": result,
        "direct_db_count": direct,
        "matches_direct_count": grouped == direct,
        "second_repair_refused": second_repair_refused,
        "unsafe_repair_refused": unsafe_repair_refused,
    }
