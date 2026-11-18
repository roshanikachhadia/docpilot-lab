"""DocPilot Day 3 toolbox - read-only tools with explicit contracts.

D03-T01: three student-owned tool functions
    get_document(document_id)      - fetch ONE development record by id
    lookup_policy(query)           - keyword-match policies, return evidence
    calculate_total(lines, tax, currency) - INR-only arithmetic wrapper

Design rules (workbook D03-T01, all enforced below):
  * Reuse, do not reinvent:
      - load_development_documents from ingest.py  (the ONLY reader of
        fixtures/documents.json, and it returns dev records ONLY, so
        holdout records can never reach a tool)
      - compute_total from learner_tasks.py        (the arithmetic)
  * No caller-supplied filesystem paths: fixtures are opened through module
    constants (FIXTURES_PATH inside ingest, POLICIES_PATH below); the
    caller only ever passes ids, queries and arithmetic values.
  * Extraction stays in ingest/app - get_document returns the ORIGINAL
    text plus source metadata and nothing parses it here.
  * All three tools are READ-ONLY with respect to business records: they
    never write files, never mutate fixtures, never touch a ledger, never
    open a network connection. Permission level: "read-only".
  * Errors are structured dicts (status/error_code/message) - not raw
    exceptions - so no stack trace ever reaches a user-facing result.
  * lookup_policy is KEYWORD matching (substring tokens), NOT semantic
    retrieval; the result says so in "match_mode".

D03-T02 (dispatcher) is added in the next section further down this file.
"""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path

# --- reuse from previous days (Day 1/2 completed these) ---------------------
from ingest import load_development_documents          # dev records ONLY
from learner_tasks import compute_total                # D02-T05 arithmetic

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

# The ONLY currency this lab baseline supports. Money never touches float.
SUPPORTED_CURRENCIES: tuple[str, ...] = ("INR",)

# Policy fixture path: a module constant, never a function parameter.
POLICIES_PATH: Path = Path(__file__).resolve().parent / "fixtures" / "policies.json"

# Every tool in this module advertises the same permission level.
PERMISSION_LEVEL = "read-only"

# Machine-readable argument specs, one entry per tool. The dispatcher
# (D03-T02) validates against THESE specs - arguments are never forwarded
# as arbitrary **kwargs.
TOOL_SPECS: dict[str, dict] = {
    "get_document": {
        "args": {"document_id": str},
        "required": ("document_id",),
    },
    "lookup_policy": {
        "args": {"query": str},
        "required": ("query",),
    },
    "calculate_total": {
        "args": {"lines": list, "tax": str, "currency": str},
        "required": ("lines", "tax", "currency"),
    },
}


# ---------------------------------------------------------------------------
# Small helpers (module-private)
# ---------------------------------------------------------------------------

def _ok(**fields) -> dict:
    """Success result shape for a tool: plain data, no envelope keys."""
    return {"status": "ok", **fields}


def _err(error_code: str, message: str, **fields) -> dict:
    """Structured error shape for a tool.

    Always carries status + error_code + human message (never a traceback),
    plus any small context fields the caller needs to fix the request.
    """
    return {"status": "error", "error_code": error_code,
            "message": message, **fields}


def _load_policies() -> list[dict]:
    """Read fixtures/policies.json through the module constant.

    Read-only, stdlib json, no caller path, no eval. The fixture is a
    teaching file (CC0-1.0, fictional policies - not accounting or law).
    """
    with POLICIES_PATH.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    policies = payload.get("policies")
    return policies if isinstance(policies, list) else []


def _keywords(query: str) -> list[str]:
    """Split a query into unique lowercase ASCII-alphanumeric tokens.

    This is the whole "retrieval algorithm": substring keyword matching.
    It has no embeddings, no vector index, no model - by design.
    """
    words = []
    for token in query.lower().split():
        cleaned = "".join(ch for ch in token if ch.isascii() and ch.isalnum())
        if cleaned and cleaned not in words:
            words.append(cleaned)
    return words


# ---------------------------------------------------------------------------
# Tool 1 - get_document
# ---------------------------------------------------------------------------

def get_document(document_id: str) -> dict:
    """Fetch one development record by id. READ-ONLY retrieval.

    Contract (see evidence/day03/01-tool-contracts.txt for the full card)
      input  : document_id - a str naming a DEVELOPMENT fixture record
      output : _ok(document_id, text, source, policy_id, split)
               - text is the ORIGINAL fixture text (never parsed here:
                 extraction is a separate step in ingest/app)
               - source is the fixture's own metadata (file, page)
      errors : _err("not_found", ...) for unknown ids / wrong types -
               the id map is built from load_development_documents(), so
               ids outside the dev split cannot be fetched at all (a
               holdout id is simply "unknown", its content unreachable)
      side effects : none (reads a fixture into memory; writes nothing)
      permission   : read-only
    """
    if not isinstance(document_id, str):
        return _err("invalid_arguments",
                    f"document_id must be a str, got {type(document_id).__name__}")

    # Build the allowed-id map from the dev-only loader. This is the
    # allowlist: unknown ids (including anything holdout) miss the map.
    dev_map = {rec["doc_id"]: rec for rec in load_development_documents()}
    record = dev_map.get(document_id)
    if record is None:
        return _err("not_found",
                    f"no development document with id {document_id!r}",
                    document_id=document_id)

    return _ok(
        document_id=record["doc_id"],
        text=record["text"],                      # original text, untouched
        source=dict(record.get("source") or {}),  # fixture metadata (file/page)
        policy_id=record.get("policy_id"),
        split=record.get("split"),
    )


# ---------------------------------------------------------------------------
# Tool 2 - lookup_policy
# ---------------------------------------------------------------------------

def lookup_policy(query: str) -> dict:
    """Keyword-match the query against fictional policies. READ-ONLY.

    Contract
      input  : query - a non-empty str
      output : _ok(query, match_mode, keywords, evidence) where each
               evidence object carries the SOURCE ID (policy_id), the
               policy TEXT, its source location (file/page/section),
               validity dates and the keywords that matched
      errors : _err("invalid_arguments", ...) for a non-str or an
               empty/whitespace query (an empty query cannot match
               anything, and guessing would fabricate evidence)
      matching: KEYWORD substring tokens ranked by match count - this is
               NOT semantic retrieval; match_mode says so in every result
      side effects : none (reads fixtures/policies.json via a constant)
      permission   : read-only
    """
    if not isinstance(query, str):
        return _err("invalid_arguments",
                    f"query must be a str, got {type(query).__name__}")
    keywords = _keywords(query)
    if not keywords:
        return _err("invalid_arguments",
                    "lookup_policy needs a non-empty query "
                    "(no keywords after normalization)")

    evidence: list[dict] = []
    for policy in _load_policies():
        text = str(policy.get("text", ""))
        haystack = (text + " " + str(policy.get("policy_id", ""))).lower()
        matched = [k for k in keywords if k in haystack]
        if not matched:
            continue
        evidence.append({
            "policy_id": policy.get("policy_id"),
            "version": policy.get("version"),
            "valid_from": policy.get("valid_from"),
            "valid_until": policy.get("valid_until"),
            "currency": policy.get("currency"),
            "approval_threshold": policy.get("approval_threshold"),
            "source": dict(policy.get("source") or {}),
            "text": text,                          # full policy text
            "matched_keywords": matched,
        })

    # Rank: most matched keywords first, policy_id ascending on ties
    # (deterministic - two runs return the same order).
    evidence.sort(key=lambda e: (-len(e["matched_keywords"]), str(e["policy_id"])))

    return _ok(
        query=query,
        match_mode="keyword matching (substring tokens) - NOT semantic retrieval",
        keywords=keywords,
        evidence=evidence,
        policies_checked=len(_load_policies()),
    )


# ---------------------------------------------------------------------------
# Tool 3 - calculate_total
# ---------------------------------------------------------------------------

def calculate_total(lines: list, tax: str, currency: str) -> dict:
    """INR-only invoice arithmetic wrapper around compute_total. READ-ONLY.

    Contract
      input  : lines - list of dicts {"quantity": <int str>,
                       "unit_price": <money str>, optional "currency"}
               tax    - money string ("19.00")
               currency - REQUIRED explicit str; only "INR" is supported
      output : _ok(amount, currency, arithmetic_inputs) where amount is a
               2-place decimal string and arithmetic_inputs lists every
               quantity, unit price and the tax actually used (audit trail)
      errors : _err("invalid_arguments", ...)      - missing/non-str/empty
               _err("unsupported_currency", ...)   - anything but INR
               _err("conflicting_currency", ...)   - line currency disagrees
               _err("invalid_arguments", ...)      - compute_total rejected
               the values (bad quantity, bad money format, empty lines)
      side effects : none (pure arithmetic; no rounding of bad input -
               unsupported values are REJECTED, never silently rounded)
      permission   : read-only (it computes and reports; it never posts,
                     pays, writes or approves anything)
    """
    # Currency is EXPLICIT and required - a total without a currency is a
    # number without meaning, so there is no default and no guessing.
    if not isinstance(currency, str) or currency == "":
        return _err("invalid_arguments",
                    "currency is required and must be a str (no default)")
    if currency not in SUPPORTED_CURRENCIES:
        return _err("unsupported_currency",
                    f"only {', '.join(SUPPORTED_CURRENCIES)} supported by this "
                    f"baseline, got {currency!r}",
                    currency=currency)

    if not isinstance(lines, list) or len(lines) == 0:
        return _err("invalid_arguments", "lines must be a non-empty list")
    if not isinstance(tax, str):
        return _err("invalid_arguments",
                    f"tax must be a str, got {type(tax).__name__}")

    # Conflicting line-level currencies are rejected BEFORE arithmetic:
    # mixing currencies inside one total would fabricate a number.
    for index, line in enumerate(lines, start=1):
        if not isinstance(line, dict):
            return _err("invalid_arguments",
                        f"line {index} must be a dict, "
                        f"got {type(line).__name__}")
        line_currency = line.get("currency")
        if line_currency is not None and line_currency != currency:
            return _err("conflicting_currency",
                        f"line {index} declares currency {line_currency!r} but "
                        f"the call declares {currency!r} - amounts not summed",
                        line_index=index)

    try:
        amount: Decimal = compute_total(lines, tax)
    except (ValueError, TypeError) as exc:
        # compute_total rejects bad values with ValueError; the message is
        # safe to show (it quotes the offending value, no stack trace).
        return _err("invalid_arguments", f"compute_total rejected input: {exc}")

    return _ok(
        amount=f"{amount:.2f}",
        currency=currency,
        arithmetic_inputs={
            "formula": "sum(quantity * unit_price) + tax",
            "lines": [
                {"quantity": ln["quantity"], "unit_price": ln["unit_price"]}
                for ln in lines
            ],
            "tax": tax,
        },
    )


# ===========================================================================
# D03-T02 - allowlisted dispatcher (the permission boundary)
# ===========================================================================
#
# WHY NOT globals()[name], eval or exec?
#   globals()[name] turns ANY string the caller sends into executable
#   capability: a name like "lookup_policy" works, but so would any other
#   function object reachable in the module (including helpers that were
#   never meant to be called from outside) - the "allowlist" becomes the
#   entire namespace, and renaming a helper silently changes permissions.
#   eval(name) additionally lets the caller submit an EXPRESSION, not a
#   name - "open('C:/x').read()", "__import__('os').system(...)" - so a
#   tool call becomes arbitrary code execution with the app's privileges.
#   exec(name) runs whole statements (loops, imports, assignments) with the
#   same result. All three skip argument validation: whatever the string
#   does, it does BEFORE any per-tool contract is consulted.
#   The dispatcher instead: validate the envelope -> check the name against
#   an explicit registry of exactly three tools -> validate that tool's
#   arguments against its spec -> only then call the function by looking it
#   up IN THE REGISTRY (a dict of already-bound callables, never an eval of
#   caller text). Rejections return structured errors and never reach a
#   tool function - proven by EXECUTION_LOG / REJECTION_LOG below.
# ===========================================================================

# Exactly three permitted tools. Values are {"func", "spec"} so the
# dispatcher validates each tool's arguments with THAT tool's spec.
TOOL_REGISTRY: dict[str, dict] = {
    "get_document": {"func": get_document, "spec": TOOL_SPECS["get_document"]},
    "lookup_policy": {"func": lookup_policy, "spec": TOOL_SPECS["lookup_policy"]},
    "calculate_total": {"func": calculate_total, "spec": TOOL_SPECS["calculate_total"]},
}

# Normalized envelope error categories (D03-T02, completed in D03-T07).
# Tool-level codes (unsupported_currency, conflicting_currency, ...) keep
# their detail in data; the envelope carries the NORMALIZED category.
_ERROR_NORMALIZATION: dict[str, str] = {
    "invalid_arguments": "invalid_arguments",
    "unsupported_currency": "invalid_arguments",
    "conflicting_currency": "invalid_arguments",
    "not_found": "not_found",
    "timeout": "timeout",
}

# Which normalized errors may be retried (D03-T07 defines the policy):
#   timeout        -> YES: transient by nature, retry within the call budget
#   internal_error -> YES: may be transient; retry is still bounded by the
#                     controller's budget/deadline, never unbounded
#   everything else-> NO: retrying cannot fix a wrong name, wrong shape or
#                     a document that does not exist; the caller must change
#                     the REQUEST, not repeat it.
_RETRYABLE_BY_CODE: dict[str, bool] = {
    "invalid_call": False,
    "unknown_tool": False,
    "invalid_arguments": False,
    "not_found": False,
    "timeout": True,
    "internal_error": True,
}

# --- instrumentation -------------------------------------------------------
# EXECUTION_LOG grows ONLY when a tool function is actually invoked.
# REJECTION_LOG grows when dispatch() refuses a call BEFORE invocation.
# Test evidence shows: 5 dispatched calls -> 1 execution + 4 rejections,
# so rejected calls provably never reached the underlying function.
EXECUTION_LOG: list[dict] = []
REJECTION_LOG: list[dict] = []


def reset_dispatcher_logs() -> None:
    """Test helper: clear both instrumentation logs (tests only)."""
    EXECUTION_LOG.clear()
    REJECTION_LOG.clear()


def _envelope(call_id, name, status, data, error_code=None, retryable=False) -> dict:
    """The ONE result shape every dispatch returns (no stack traces)."""
    return {
        "tool_call_id": call_id,
        "name": name,
        "status": status,
        "data": data,
        "error_code": error_code,
        "retryable": retryable,
    }


def _reject(call_id, name, category: str, message: str) -> dict:
    """Structured pre-execution rejection + rejection instrumentation."""
    REJECTION_LOG.append({"tool_call_id": call_id, "name": name,
                          "error_code": category, "message": message})
    return _envelope(call_id, name, "error",
                     {"message": message}, error_code=category,
                     retryable=_RETRYABLE_BY_CODE[category])


def _validate_args(spec: dict, args: dict) -> str | None:
    """Per-tool argument validation. Returns an error message or None.

    Checks, in order: required keys present, no UNEXPECTED keys (so
    arbitrary keyword arguments can never be forwarded), every value's
    type matches the spec. Nothing is executed here.
    """
    required: tuple = spec["required"]
    allowed: dict = spec["args"]
    for key in required:
        if key not in args:
            return (f"missing required argument {key!r} "
                    f"(required: {', '.join(required)})")
    for key, value in args.items():
        if key not in allowed:
            return (f"unexpected argument {key!r} - allowed arguments: "
                    f"{', '.join(sorted(allowed))}")
        expected = allowed[key]
        if not isinstance(value, expected):
            return (f"argument {key!r} must be {expected.__name__}, "
                    f"got {type(value).__name__}")
    return None


def dispatch(call, *, registry: dict | None = None) -> dict:
    """Validate a call object and execute it ONLY if every gate passes.

    Call object (internal format): {"id": str, "name": str, "args": dict}
      - exactly these three fields; extra envelope fields are rejected
      - `id` becomes tool_call_id in the result and links observation to
        the exact proposed call (survives retries and parallel branches)

    Gates, in order (validation ALWAYS precedes invocation):
      1. envelope shape     -> invalid_call
      2. allowlist (registry contains the name?) -> unknown_tool
      3. per-tool arguments (required/typed/whitelisted) -> invalid_arguments
      4. invoke the registry-bound callable -> ok | tool error normalized
         to {invalid_arguments, not_found, timeout, internal_error}

    Result: {tool_call_id, name, status, data, error_code, retryable}.
    Exceptions are converted to messages - raw stack traces never leak.

    `registry` is a TEST-ONLY seam (D03-T07's controlled TimeoutError tool).
    The default - and the only registry the scripted controller, demos and
    tests below use - is TOOL_REGISTRY with exactly the three read-only
    tools; no destructive tool exists in it.
    """
    active: dict = TOOL_REGISTRY if registry is None else registry

    # ---- gate 1: envelope -------------------------------------------------
    if not isinstance(call, dict):
        return _reject(None, None, "invalid_call",
                       "call object must be a dict with id, name, args")
    call_id = call.get("id") if isinstance(call.get("id"), str) else None
    name = call.get("name") if isinstance(call.get("name"), str) else None
    extra = [k for k in call if k not in ("id", "name", "args")]
    if extra:
        return _reject(call_id, name, "invalid_call",
                       f"unexpected field(s) in call envelope: "
                       f"{', '.join(sorted(extra))} (allowed: id, name, args)")
    if call_id is None or call_id == "":
        return _reject(call_id, name, "invalid_call",
                       "call object needs a non-empty string 'id'")
    if name is None or name == "":
        return _reject(call_id, name, "invalid_call",
                       "call object needs a non-empty string 'name'")
    if "args" not in call:
        return _reject(call_id, name, "invalid_call",
                       "call object is missing the 'args' field")
    args = call["args"]
    if not isinstance(args, dict):
        return _reject(call_id, name, "invalid_arguments",
                       f"args must be a dict, got {type(args).__name__}")

    # ---- gate 2: allowlist ----------------------------------------------
    entry = active.get(name)
    if entry is None:
        # The rejection names what IS allowed - the registry never becomes
        # a discovery oracle for functions outside it.
        return _reject(call_id, name, "unknown_tool",
                       f"tool {name!r} is not in the allowlist "
                       f"(allowed: {', '.join(sorted(active))})")

    # ---- gate 3: per-tool arguments --------------------------------------
    problem = _validate_args(entry["spec"], args)
    if problem is not None:
        return _reject(call_id, name, "invalid_arguments", problem)

    # ---- gate 4: invoke ---------------------------------------------------
    # Only now is the function reached, and only with the validated keys.
    EXECUTION_LOG.append({"tool_call_id": call_id, "name": name,
                          "args": dict(args)})
    try:
        result = entry["func"](**args)          # exact validated kwargs
    except TimeoutError as exc:
        return _envelope(call_id, name, "error",
                         {"message": f"timeout: {exc}"}, error_code="timeout",
                         retryable=True)
    except ValueError as exc:
        # Our own tools raise ValueError with safe, crafted messages.
        return _envelope(call_id, name, "error",
                         {"message": f"invalid arguments: {exc}"},
                         error_code="invalid_arguments", retryable=False)
    except Exception as exc:                    # noqa: BLE001 - normalized
        # Anything else is an internal failure. Only the exception TYPE is
        # reported - no str(exc), no traceback - because exception text can
        # contain local paths or other internals.
        return _envelope(call_id, name, "error",
                         {"message": f"internal error ({type(exc).__name__}) "
                                     f"inside tool {name!r}"},
                         error_code="internal_error", retryable=True)

    # Tool returned a structured domain error -> normalize the category,
    # keep the tool's detailed code + message inside data.
    if isinstance(result, dict) and result.get("status") == "error":
        raw_code = result.get("error_code", "internal_error")
        category = _ERROR_NORMALIZATION.get(raw_code, "internal_error")
        return _envelope(call_id, name, "error", result,
                         error_code=category,
                         retryable=_RETRYABLE_BY_CODE[category])

    return _envelope(call_id, name, "ok", result,
                     error_code=None, retryable=False)


# ===========================================================================
# D03-T04 - manual tools vs model-bound interfaces
# ===========================================================================

# --- STEP 1: JSON-schema-style description for lookup_policy ---------------
# Advertising a schema to a model is a COURTESY to the caller; the REAL
# validation stays in tools.lookup_policy + the dispatcher's TOOL_SPECS.
# The schema never replaces runtime validation (models do not always
# respect the schema they were shown).
LOOKUP_POLICY_SCHEMA: dict = {
    "name": "lookup_policy",
    "purpose": ("Keyword-match a query against DocPilot's fictional policy "
                "fixture and return evidence objects (source id, source "
                "location, full text, validity dates, matched keywords). "
                "Read-only; keyword substring matching, NOT semantic "
                "retrieval."),
    "input_schema": {                      # JSON-schema-style OBJECT argument
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": ("Non-empty search words, e.g. 'Approval "
                                "Threshold'. Matched as lowercase substring "
                                "tokens against policy text and ids."),
            },
        },
        "required": ["query"],
        "additionalProperties": False,     # unexpected fields are not valid
    },
    "permission_level": "read-only",
    "authoritative_validation": ("tools.lookup_policy + dispatcher "
                                 "TOOL_SPECS['lookup_policy'] - this schema "
                                 "is advertised, never trusted"),
}

# --- STEP 3: one small DOCUMENTED sample provider format -------------------
# This lab controls this format. It is a TEACHING format for the adapter
# exercise - NOT a claim about any real provider's wire format.
PROVIDER_CALL_FORMAT_DOC = """
DOCUMENTED SAMPLE PROVIDER TOOL-CALL FORMAT (this project's own format):
  {
    "call_reference": str,     # correlation id for this proposal -> tool_call_id
    "tool": str,               # proposed tool name (e.g. "lookup_policy")
    "arguments": object|str    # argument object, OR a JSON-encoded object
                               # as text (many providers send arguments as
                               # a string - the ADAPTER parses that once)
  }
DOCUMENTED SAMPLE RESULT FORMAT (what goes back to the model):
  {
    "call_reference": str,     # echoes the proposal's id (correlation)
    "tool": str,
    "status": "ok" | "error",
    "content": object,         # the observation payload (or {message: ...})
    "error_code": str | None
  }
Stages this maps onto (workbook provider/tool-binding reference R04-S1):
  advertise schemas -> receive proposed call -> adapt -> validate+execute
  (dispatch) -> send tool-result message (same call_reference) -> request
  the next model response.
"""


def adapt_provider_call(provider_call: dict) -> dict:
    """Convert ONE documented sample provider proposal into the internal
    {"id","name","args"} envelope. Raises ValueError on malformed input.

    Boundary rule: the adapter normalizes SHAPE only (fields, id mapping,
    JSON-encoding of arguments). It does NOT decide whether the tool name
    is allowed or the values are legal - dispatch() does that, always.
    A model proposing a valid name proves nothing about its arguments.
    """
    if not isinstance(provider_call, dict):
        raise ValueError("provider_call must be a dict, got "
                         f"{type(provider_call).__name__}")
    allowed = ("call_reference", "tool", "arguments")
    extra = [k for k in provider_call if k not in allowed]
    if extra:
        raise ValueError(f"unexpected field(s) in provider_call: "
                         f"{', '.join(sorted(extra))} "
                         f"(allowed: {', '.join(allowed)})")
    missing = [k for k in allowed if k not in provider_call]
    if missing:
        raise ValueError(f"provider_call missing field(s): "
                         f"{', '.join(missing)}")
    reference = provider_call["call_reference"]
    if not isinstance(reference, str) or reference == "":
        raise ValueError("call_reference must be a non-empty str")
    tool = provider_call["tool"]
    if not isinstance(tool, str) or tool == "":
        raise ValueError("tool must be a non-empty str")

    arguments = provider_call["arguments"]
    if isinstance(arguments, str):
        # Provider sent arguments as JSON TEXT: this is the ONE place that
        # parses it (the dispatcher still rejects a string 'args' if a
        # caller bypasses the adapter - defense in depth, see breakIt).
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(f"arguments is not valid JSON: {exc.msg} "
                             f"(position {exc.pos})") from None
        if not isinstance(arguments, dict):
            raise ValueError("arguments JSON must decode to an object, got "
                             f"{type(arguments).__name__}")
    elif not isinstance(arguments, dict):
        raise ValueError("arguments must be an object or a JSON-encoded "
                         f"object string, got {type(arguments).__name__}")

    return {"id": reference, "name": tool, "args": arguments}


def adapt_tool_result(envelope: dict, provider_call: dict) -> dict:
    """Convert a dispatch envelope back into the documented sample result
    message: the SAME call_reference goes back so the model can correlate
    observation to proposal (never a naked answer)."""
    return {
        "call_reference": provider_call["call_reference"],
        "tool": envelope["name"],
        "status": envelope["status"],
        "content": envelope["data"],
        "error_code": envelope["error_code"],
    }


# --- STEP 7: toy legacy marker response ------------------------------------
# "CALL_TOOL:" + JSON. A BOUNDED illustrative teaching format - NOT a claim
# about any provider's real historical syntax. The parser strips ONLY this
# known prefix; nothing else is guessed or trimmed, and the result is still
# the same internal envelope -> still the same dispatcher validation.
LEGACY_MARKER = "CALL_TOOL:"


def parse_legacy_marker(text: str) -> dict:
    """Parse a legacy marker string into {"id","name","args"}.

    Raises ValueError for: non-str input, missing marker prefix,
    malformed JSON after the prefix, payload without name/args, and
    malformed args. No prefix guessing, no eval, no tolerant scraping.
    """
    if not isinstance(text, str):
        raise ValueError(f"legacy response must be a str, got {type(text).__name__}")
    if not text.startswith(LEGACY_MARKER):
        raise ValueError("missing CALL_TOOL: prefix - refusing to guess "
                         f"(starts with {text[:30]!r})")
    payload_text = text[len(LEGACY_MARKER):]        # strip ONLY the prefix
    try:
        payload = json.loads(payload_text)          # stdlib parser, no eval
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON after prefix: {exc.msg} "
                         f"(position {exc.pos})") from None
    if not isinstance(payload, dict):
        raise ValueError("legacy payload must be a JSON object")
    if "name" not in payload or "args" not in payload:
        raise ValueError("legacy payload needs 'name' and 'args'")
    if not isinstance(payload["name"], str) or payload["name"] == "":
        raise ValueError("legacy 'name' must be a non-empty str")
    args = payload["args"]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed args JSON: {exc.msg} "
                             f"(position {exc.pos})") from None
    if not isinstance(args, dict):
        raise ValueError("legacy 'args' must be a JSON object")
    # Deterministic id per message content (sha1 of the raw text) so the
    # original proposal stays correlatable across runs.
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return {"id": f"legacy-{digest}", "name": payload["name"], "args": args}
