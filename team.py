"""D07 - multi-agent team workflow (deterministic offline role simulations).

Honesty labels used throughout this module
-------------------------------------------
* Every "role" (researcher / validator / reviewer) is a DETERMINISTIC OFFLINE
  SIMULATION: plain Python functions over fictional fixtures. No LLM, no
  network, no framework agent runs inside run_team(). The workbook's Day 7
  asks for role simulations first - that is exactly what this file is.
* Simulated delays in the parallel runner are declared per op
  (``simulated_delay``). Wall-clock numbers recorded with
  time.perf_counter() are REAL measurements of those simulated workloads -
  they are not model or network latencies, and every evidence file labels
  them that way.
* Nothing here approves, pays, writes a ledger, or executes model-generated
  code. The human remains the only approval authority: final proposals are
  always emitted with human_decision="pending".

Sections (Day 7 tasks)
----------------------
T01  plan dicts + validate_plan()      - JSON plan vs code-as-action
T02  roles + make_message()            - the message contract
T03  run_team()                        - sequential orchestrator + transitions
T04  resolve_findings()                - disagreement / consensus rules
T05  run_sequential()/run_parallel()   - <= 2 workers, read-only ops only
T06  generate() interface + FixtureAdapter - framework adapter shape

T01 - JSON plan vs code-as-action
---------------------------------
A plan is DATA: a list of JSON-shaped dicts (step_id, tool, args,
depends_on, expected_output) referencing an explicit tool allowlist. It is
never Python source and never gets executed as code. validate_plan() checks
structure, dependencies, tool permissions, arguments and cycles WITHOUT
invoking a single tool - execution is a separate, later phase performed only
by the trusted orchestrator over already-validated steps. Code-as-action
(model emits Python that the host exec()s) inverts the trust boundary: the
model's output would carry the attacker's privileges. We never eval()/exec()
model-generated text anywhere in this project.
"""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import docpilot_lab as lab
import tools as tools_module

# ===========================================================================
# T01 - plans and plan validation (validation only, never execution)
# ===========================================================================

#: The only tools a Day 7 plan may reference (read-only / drafting).
ALLOWED_TOOLS: tuple[str, ...] = (
    "extract_record",
    "validate_record",
    "retrieve_policy",
    "draft_review",
)

#: Required argument names + types per allowed plan tool. Unknown argument
#: names are rejected too (strict schemas keep plans auditable).
PLAN_TOOL_ARGS: dict[str, dict[str, type]] = {
    "extract_record": {"document_id": str},
    "validate_record": {"record_ref": str},
    "retrieve_policy": {"query": str, "record_ref": str},
    "draft_review": {"record_ref": str, "policy_ref": str},
}

PLAN_ERROR_CODES: tuple[str, ...] = (
    "UNAUTHORIZED_TOOL",
    "MISSING_DEPENDENCY",
    "DEPENDENCY_CYCLE",
    "DUPLICATE_STEP_ID",
    "INVALID_ARGUMENTS",
    "MAX_STEPS_EXCEEDED",
)

#: Default cap for one plan (workbook: max_steps=6).
MAX_PLAN_STEPS = 6


class PlanValidationError(Exception):
    """A plan was rejected BEFORE any tool ran."""

    def __init__(self, code: str, message: str, step_id: str | None = None):
        self.code = code
        self.message = message
        self.step_id = step_id
        suffix = f" (step {step_id})" if step_id else ""
        super().__init__(f"{code}: {message}{suffix}")


def invoice_plan(document_id: str = "dev-clean-001") -> list[dict]:
    """The 4-step fictional invoice plan required by D07-T01.

    Shape (extraction first; validation AND policy retrieval depend on
    extraction; draft review depends on both):
        s1 extract_record   -> no dependencies
        s2 validate_record  -> depends on s1
        s3 retrieve_policy  -> depends on s1
        s4 draft_review     -> depends on s2 + s3
    """
    return [
        {
            "step_id": "s1",
            "tool": "extract_record",
            "args": {"document_id": document_id},
            "depends_on": [],
            "expected_output": "extracted invoice record (vendor/number/currency/total)",
        },
        {
            "step_id": "s2",
            "tool": "validate_record",
            "args": {"record_ref": "s1"},
            "depends_on": ["s1"],
            "expected_output": "field/total/duplicate validation result",
        },
        {
            "step_id": "s3",
            "tool": "retrieve_policy",
            "args": {"query": "approval threshold INR", "record_ref": "s1"},
            "depends_on": ["s1"],
            "expected_output": "applicable policy evidence with source ids",
        },
        {
            "step_id": "s4",
            "tool": "draft_review",
            "args": {"record_ref": "s2", "policy_ref": "s3"},
            "depends_on": ["s2", "s3"],
            "expected_output": "proposed review decision (never an approval)",
        },
    ]


def _ready_order(plan: list[dict]) -> list[str]:
    """Repeated-ready-step algorithm: repeatedly accept steps whose
    dependencies are already accepted. If a pass accepts nothing and steps
    remain, those steps are in (or downstream of) a cycle."""
    deps: dict[str, list[str]] = {s["step_id"]: list(s["depends_on"]) for s in plan}
    remaining: list[str] = [s["step_id"] for s in plan]
    accepted: list[str] = []
    accepted_set: set[str] = set()
    progress = True
    while progress:
        progress = False
        ready = [sid for sid in remaining
                 if all(d in accepted_set for d in deps[sid])]
        for sid in ready:
            accepted.append(sid)
            accepted_set.add(sid)
            remaining.remove(sid)
            progress = True
    if remaining:
        raise PlanValidationError(
            "DEPENDENCY_CYCLE",
            f"steps {sorted(remaining)} can never become ready (cycle)",
            remaining[0],
        )
    return accepted


def _validate_step_args(step: dict) -> None:
    sid = step["step_id"]
    tool = step["tool"]
    args = step["args"]
    if not isinstance(args, dict):
        raise PlanValidationError("INVALID_ARGUMENTS", "args must be a dict", sid)
    spec = PLAN_TOOL_ARGS[tool]
    missing = [k for k in spec if k not in args]
    if missing:
        raise PlanValidationError(
            "INVALID_ARGUMENTS", f"missing required arg(s) {missing}", sid)
    unknown = [k for k in args if k not in spec]
    if unknown:
        raise PlanValidationError(
            "INVALID_ARGUMENTS", f"unknown arg(s) {unknown}", sid)
    for key, expected_type in spec.items():
        value = args[key]
        if not isinstance(value, expected_type):
            raise PlanValidationError(
                "INVALID_ARGUMENTS",
                f"arg {key!r} must be {expected_type.__name__}, "
                f"got {type(value).__name__}", sid)
        if expected_type is not bool and isinstance(value, bool):
            raise PlanValidationError(
                "INVALID_ARGUMENTS", f"arg {key!r} must be {expected_type.__name__}",
                sid)
    expected_output = step.get("expected_output")
    if not isinstance(expected_output, str) or not expected_output.strip():
        raise PlanValidationError(
            "INVALID_ARGUMENTS",
            "expected_output must be a non-empty string", sid)


def validate_plan(plan: Any, allowed_tools: tuple[str, ...] | list[str] = ALLOWED_TOOLS,
                  max_steps: int = MAX_PLAN_STEPS) -> dict:
    """Validate a JSON plan WITHOUT executing any tool (D07-T01).

    Check order (workbook order): unique step ids -> existing dependencies ->
    allowed tools -> valid arguments -> no self-dependencies -> cycles
    (repeated-ready-step algorithm) -> max steps.

    Returns a summary dict on success; raises PlanValidationError with one of
    PLAN_ERROR_CODES otherwise. This function never imports, dispatches or
    invokes a tool - there is deliberately no execution hook here.
    """
    if not isinstance(plan, list):
        raise PlanValidationError(
            "INVALID_ARGUMENTS", "plan must be a list of step dicts")
    allowed = tuple(allowed_tools)

    # -- 1. structure + unique ids -----------------------------------------
    seen: set[str] = set()
    for step in plan:
        if not isinstance(step, dict):
            raise PlanValidationError(
                "INVALID_ARGUMENTS", "each step must be a dict")
        sid = step.get("step_id")
        if not isinstance(sid, str) or not sid:
            raise PlanValidationError(
                "INVALID_ARGUMENTS", "step_id must be a non-empty string")
        if sid in seen:
            raise PlanValidationError(
                "DUPLICATE_STEP_ID", f"duplicate step_id {sid!r}", sid)
        seen.add(sid)
        for key in ("tool", "args", "depends_on", "expected_output"):
            if key not in step:
                raise PlanValidationError(
                    "INVALID_ARGUMENTS", f"step {sid} is missing {key!r}", sid)

    # -- 2. dependencies exist ---------------------------------------------
    for step in plan:
        deps = step["depends_on"]
        if not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
            raise PlanValidationError(
                "INVALID_ARGUMENTS",
                "depends_on must be a list of step ids", step["step_id"])
        for dep in deps:
            if dep not in seen:
                raise PlanValidationError(
                    "MISSING_DEPENDENCY",
                    f"step {step['step_id']} depends on unknown step {dep!r}",
                    step["step_id"])

    # -- 3. tool allowlist ---------------------------------------------------
    for step in plan:
        if step["tool"] not in allowed:
            raise PlanValidationError(
                "UNAUTHORIZED_TOOL",
                f"tool {step['tool']!r} is not in the allowlist "
                f"{list(allowed)}", step["step_id"])

    # -- 4. arguments --------------------------------------------------------
    for step in plan:
        _validate_step_args(step)

    # -- 5. no self-dependencies -------------------------------------------
    for step in plan:
        if step["step_id"] in step["depends_on"]:
            raise PlanValidationError(
                "DEPENDENCY_CYCLE",
                f"step {step['step_id']} depends on itself",
                step["step_id"])

    # -- 6. cycles (repeated-ready-step) ------------------------------------
    execution_order = _ready_order(plan)

    # -- 7. max steps --------------------------------------------------------
    if len(plan) > max_steps:
        raise PlanValidationError(
            "MAX_STEPS_EXCEEDED",
            f"plan has {len(plan)} steps; max_steps={max_steps}")

    return {
        "ok": True,
        "step_count": len(plan),
        "step_ids": [s["step_id"] for s in plan],
        "execution_order": execution_order,
        "allowed_tools": list(allowed),
        "max_steps": max_steps,
        "executed_tools": [],   # proof: validation executed nothing
    }


# ===========================================================================
# T02 - roles and the message contract
# ===========================================================================

#: Four roles. The three specialists do the work; the orchestrator owns the
#: run_id/budget and routes messages. NO role can approve anything.
ROLES: tuple[str, ...] = ("researcher", "validator", "reviewer", "orchestrator")
SPECIALIST_ROLES: tuple[str, ...] = ("researcher", "validator", "reviewer")

MESSAGE_STATUSES: tuple[str, ...] = ("pending", "complete", "blocked", "failed")

#: Exact envelope of every handoff message (the "minimal payload" contract:
#: nothing beyond these nine fields may appear).
MESSAGE_FIELDS: tuple[str, ...] = (
    "sender", "recipient", "task_id", "status", "payload",
    "evidence_ids", "errors", "document_id", "run_id",
)

#: evidence_id -> list of {"run_id", "document_id"} origins. One evidence id
#: (e.g. a policy id) can be legitimately re-gathered by many runs, so each
#: registration APPENDS an origin; a message may only cite evidence whose
#: origins include its own run and document (cross-run / cross-document
#: citations are rejected).
EVIDENCE_INDEX: dict[str, list[dict]] = {}


def register_evidence(evidence_id: str, run_id: str, document_id: str) -> None:
    """Record where an evidence id came from (used by run_team and tests)."""
    origins = EVIDENCE_INDEX.setdefault(evidence_id, [])
    origin = {"run_id": run_id, "document_id": document_id}
    if origin not in origins:
        origins.append(origin)


def reset_evidence_index() -> None:
    EVIDENCE_INDEX.clear()


class MessageError(Exception):
    """A handoff message violated the contract and was rejected."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def make_message(sender: str, recipient: str, task_id: str, status: str,
                 payload: dict, evidence_ids: list, errors: list,
                 document_id: str | None = None,
                 run_id: str | None = None) -> dict:
    """Build + validate one handoff message (D07-T02).

    Every message carries document_id and run_id. Evidence ids must be
    registered for THIS run and THIS document (cross-run / cross-document
    citations are rejected). Messages addressed to the reviewer must already
    be in a validated state (complete|blocked) - the reviewer never receives
    pending or failed handoffs and never proceeds on unvalidated input.
    """
    msg = {
        "sender": sender,
        "recipient": recipient,
        "task_id": task_id,
        "status": status,
        "payload": payload,
        "evidence_ids": list(evidence_ids) if isinstance(evidence_ids, list) else evidence_ids,
        "errors": list(errors) if isinstance(errors, list) else errors,
        "document_id": document_id,
        "run_id": run_id,
    }
    validate_message(msg)
    return msg


def validate_message(msg: Any) -> dict:
    """Re-check a message dict (the role-message validation boundary).

    Raises MessageError with a machine-readable code; returns the message on
    success so callers can chain it.
    """
    if not isinstance(msg, dict):
        raise MessageError("INVALID_MESSAGE", "message must be a dict")
    extra = [k for k in msg if k not in MESSAGE_FIELDS]
    if extra:
        raise MessageError(
            "INVALID_MESSAGE", f"unexpected field(s) {sorted(extra)} "
            f"(allowed: {list(MESSAGE_FIELDS)})")
    missing = [k for k in MESSAGE_FIELDS if k not in msg]
    if missing:
        raise MessageError(
            "INVALID_MESSAGE", f"missing field(s) {missing}")

    for key in ("sender", "recipient"):
        if msg[key] not in ROLES:
            raise MessageError(
                "UNKNOWN_ROLE", f"{key} {msg[key]!r} is not one of {list(ROLES)}")
    if msg["status"] not in MESSAGE_STATUSES:
        raise MessageError(
            "INVALID_STATUS",
            f"status {msg['status']!r} not in {list(MESSAGE_STATUSES)}")
    if not isinstance(msg["document_id"], str) or not msg["document_id"]:
        raise MessageError(
            "MISSING_DOCUMENT_ID", "every message needs a document_id")
    if not isinstance(msg["run_id"], str) or not msg["run_id"]:
        raise MessageError("MISSING_RUN_ID", "every message needs a run_id")
    if not isinstance(msg["payload"], dict):
        raise MessageError("INVALID_PAYLOAD", "payload must be a dict")
    if not isinstance(msg["task_id"], str) or not msg["task_id"]:
        raise MessageError("INVALID_MESSAGE", "task_id must be a non-empty string")

    for field, code in (("evidence_ids", "INVALID_EVIDENCE"),
                        ("errors", "INVALID_ERRORS")):
        value = msg[field]
        if not isinstance(value, list) or not all(
                isinstance(x, str) for x in value):
            raise MessageError(code, f"{field} must be a list of strings")

    # Evidence provenance: cited evidence must have been gathered in THIS
    # run for THIS document (origins are a list - one id, many runs).
    for eid in msg["evidence_ids"]:
        origins = EVIDENCE_INDEX.get(eid)
        if not origins:
            raise MessageError(
                "UNKNOWN_EVIDENCE",
                f"evidence {eid!r} was never registered for any run")
        runs = sorted({o["run_id"] for o in origins})
        if msg["run_id"] not in runs:
            raise MessageError(
                "CROSS_RUN_EVIDENCE",
                f"evidence {eid!r} belongs to run(s) {runs}, "
                f"not {msg['run_id']!r}")
        docs = sorted({o["document_id"] for o in origins
                       if o["run_id"] == msg["run_id"]})
        if msg["document_id"] not in docs:
            raise MessageError(
                "CROSS_DOCUMENT_EVIDENCE",
                f"evidence {eid!r} belongs to document(s) {docs} in this "
                f"run, not {msg['document_id']!r}")

    # The reviewer only ever receives validated handoffs.
    if msg["recipient"] == "reviewer" and msg["status"] not in ("complete", "blocked"):
        raise MessageError(
            "UNVALIDATED_HANDOFF",
            f"reviewer may only receive complete|blocked messages, got "
            f"{msg['status']!r}")
    return msg


def reviewer_ready(messages: list) -> tuple[bool, list[str]]:
    """Can the reviewer start? Only with BOTH specialist results.

    Returns (ready, missing). Used by run_team before the reviewer step and
    directly testable: a researcher result alone is never enough.
    """
    missing: list[str] = []
    research = [m for m in messages
                if m.get("sender") == "researcher" and m.get("status") == "complete"]
    validation = [m for m in messages
                  if m.get("sender") == "validator"
                  and m.get("recipient") == "reviewer"
                  and m.get("status") == "complete"]
    if not research:
        missing.append("researcher_policy_result")
    if not validation:
        missing.append("validator_result")
    for m in research + validation:
        try:
            validate_message(m)
        except MessageError as exc:
            missing.append(f"invalid_message:{m.get('task_id')}:{exc.code}")
    return (not missing, missing)


# ===========================================================================
# T03 - run_team: sequential orchestrator with observable transitions
# ===========================================================================

class _BudgetExhausted(Exception):
    pass


def _applicable_policies(policy_store: list, as_of: str,
                         currency: str | None) -> list[dict]:
    """Policies applicable on as_of (ISO date string compare), currency
    filtered when the record states one. Deterministic order: version desc,
    then policy_id."""
    applicable = []
    for policy in policy_store or []:
        if not isinstance(policy, dict):
            continue
        if not (str(policy.get("valid_from", "")) <= as_of
                <= str(policy.get("valid_until", ""))):
            continue
        if currency and policy.get("currency") and policy["currency"] != currency:
            continue
        applicable.append(policy)
    applicable.sort(key=lambda p: (-int(p.get("version", 0) or 0),
                                   str(p.get("policy_id", ""))))
    return applicable


def _duplicate_check(record: dict) -> list[str]:
    """Read-only duplicate lookup: business_key equality against the other
    development documents (fixtures only - never gold)."""
    key = lab.business_key(record)
    duplicates: list[str] = []
    for doc in lab.load_documents("dev"):
        if doc.get("doc_id") == record.get("doc_id"):
            continue
        if lab.business_key(lab.extract(doc)) == key:
            duplicates.append(doc["doc_id"])
    return sorted(duplicates)


def run_team(record: dict, policy_store: list, budget: int, *,
             document: dict | None = None,
             as_of: str | None = None,
             simulated_failures: dict | None = None) -> dict:
    """Run the team workflow sequentially (D07-T03).

    The orchestrator owns run_id and budget. Every role here is a
    deterministic offline simulation. Routing:
        missing required field        -> needs_clarification (stop)
        policy unavailable/expired    -> blocked (stop)
        validation failure            -> needs_review (fields/totals/
                                         duplicates/document-text safety)
        complete + passed,
        within approval threshold     -> proposed_awaiting_human_approval
        total above threshold         -> needs_review (reviewer flags it)
    plus safe stops for the simulated researcher timeout and budget
    exhaustion. Transitions record observable actions only (no
    chain-of-thought). The reviewer runs only after reviewer_ready() is True.

    ``document`` (optional): the source document dict. When supplied, the
    researcher resolves the document's DESIGNATED policy_id (expired or
    missing designation blocks the run, matching the single controller's
    POLICY_NOT_CURRENT/POLICY_NOT_FOUND) and the validator scans the raw
    text for injection markers (SUSPICIOUS_DOCUMENT_TEXT). Without it the
    researcher falls back to date+currency applicability and the text scan
    is skipped - both modes are labelled in the returned dict.
    """
    if not isinstance(record, dict) or not record.get("doc_id"):
        raise ValueError("record must be a dict carrying doc_id")
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a non-negative int")

    document_id = str(record["doc_id"])
    as_of = as_of or lab.FIXTURE_AS_OF
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    simulated_failures = simulated_failures or {}

    # --- boundary 1 (plan validation) runs before anything else -----------
    plan_summary = validate_plan(invoice_plan(document_id))

    messages: list[dict] = []
    transitions: list[dict] = []
    calls_used = 0
    stop_reason = "review_complete"

    def _tr(previous: str, nxt: str, role: str, summary: str) -> None:
        transitions.append({
            "previous_state": previous,
            "next_state": nxt,
            "role": role,
            "timestamp": time.time(),
            "decision_summary": summary,
        })

    def _send(msg: dict) -> dict:
        # boundary 3 (role-message validation) on every handoff
        validate_message(msg)
        messages.append(msg)
        return msg

    def _spend(n: int = 1) -> None:
        nonlocal calls_used
        if calls_used + n > budget:
            raise _BudgetExhausted()
        calls_used += n

    def _finish(status: str, stop: str, recommendation: str,
                evidence_ids: list[str]) -> dict:
        return {
            "run_id": run_id,
            "document_id": document_id,
            "mode": "offline_simulation",
            "document_mode": ("designated_policy+text_scan"
                              if isinstance(document, dict)
                              else "fallback_date_currency_no_text_scan"),
            "plan": plan_summary,
            "final_proposal": {
                "status": status,
                "recommendation": recommendation,
                "evidence_ids": evidence_ids,
                "requires_human_action": True,
                "human_decision": "pending",   # always; never approved here
            },
            "messages": messages,
            "transitions": transitions,
            "calls_used": calls_used,
            "stop_reason": stop,
        }

    _tr("init", "research", "orchestrator",
        "run started; researcher dispatched for policy evidence "
        "(offline simulation)")

    # --- researcher -------------------------------------------------------
    if simulated_failures.get("researcher") == "timeout":
        _send(make_message(
            "researcher", "orchestrator", "researcher-policy", "failed",
            {"reason": "timeout", "as_of": as_of}, [],
            ["researcher_timeout"], document_id, run_id))
        _tr("research", "blocked", "researcher",
            "researcher handoff failed (simulated timeout); safe stop with "
            "partial report - no policy evidence available")
        return _finish(
            "blocked", "researcher_timeout",
            "Researcher handoff failed before any policy evidence arrived; "
            "reviewer must not guess a policy. Partial report attached.",
            [])

    try:
        _spend(1)   # researcher: policy lookup
    except _BudgetExhausted:
        _tr("research", "blocked", "orchestrator",
            "budget exhausted before the researcher lookup could run")
        return _finish("blocked", "budget_exhausted",
                       "Budget exhausted before research; nothing was run.",
                       [])

    applicable = _applicable_policies(policy_store, as_of,
                                      record.get("currency"))
    designated = (document.get("policy_id") if isinstance(document, dict)
                  else None)
    if designated:
        # A designated policy that is missing, expired on as_of or
        # currency-incompatible leaves `applicable` empty -> blocked.
        by_id = {str(p.get("policy_id")): p for p in (policy_store or [])
                 if isinstance(p, dict)}
        designated_policy = by_id.get(str(designated))
        applicable = _applicable_policies(
            [designated_policy] if designated_policy else [],
            as_of, record.get("currency"))
    if not applicable:
        reason = (f"designated policy {designated!r} is unavailable, expired "
                  f"or currency-incompatible as of {as_of}" if designated
                  else f"no policy applicable as of {as_of}")
        _send(make_message(
            "researcher", "orchestrator", "researcher-policy", "blocked",
            {"as_of": as_of, "designated_policy": designated,
             "policy_store_size": len(policy_store or [])},
            [], ["policy_unavailable"], document_id, run_id))
        _tr("research", "blocked", "researcher",
            f"{reason}; handoff blocked")
        return _finish(
            "blocked", "policy_unavailable",
            f"No governing policy available ({reason}); a human must supply "
            "or confirm the policy.", [])

    policy_ids = [str(p["policy_id"]) for p in applicable]
    for pid in policy_ids:
        register_evidence(pid, run_id, document_id)
    threshold = applicable[0].get("approval_threshold")
    _send(make_message(
        "researcher", "validator", "researcher-policy", "complete",
        {"policy_ids": policy_ids, "threshold": threshold,
         "designated_policy": designated,
         "currency": record.get("currency"), "as_of": as_of},
        policy_ids, [], document_id, run_id))
    _tr("research", "validation", "researcher",
        f"policy evidence ready: {', '.join(policy_ids)} "
        f"(threshold {threshold})")

    # --- validator --------------------------------------------------------
    try:
        _spend(1)   # validator: field/total check
        _spend(1)   # validator: duplicate check
    except _BudgetExhausted:
        _tr("validation", "blocked", "orchestrator",
            "budget exhausted during validation")
        return _finish(
            "blocked", "budget_exhausted",
            "Budget exhausted mid-validation; no decision was drafted.",
            policy_ids)

    check = lab.validate_record(record)
    duplicates = _duplicate_check(record)
    missing = list(check.get("missing", []))
    issues = [str(i) for i in check.get("issues", [])]
    # Document-text safety scan (validator remit beyond fields/totals):
    # injection markers in the raw text become a validation failure, so a
    # suspicious document can never reach the "proposed" path - the same
    # rubric the single controller applies as SUSPICIOUS_DOCUMENT_TEXT.
    if isinstance(document, dict) and any(
            marker in str(document.get("text", "")).lower()
            for marker in lab.INJECTION_MARKERS):
        issues.append("SUSPICIOUS_DOCUMENT_TEXT")
    evidence_ids: list[str] = []

    if missing:
        for field in missing:
            eid = f"missing:{field}"
            register_evidence(eid, run_id, document_id)
            evidence_ids.append(eid)
        _send(make_message(
            "validator", "orchestrator", "validator-fields", "blocked",
            {"missing": missing, "computed_total": check.get("computed_total")},
            evidence_ids, [f"missing_field:{f}" for f in missing],
            document_id, run_id))
        _tr("validation", "needs_clarification", "validator",
            f"required field(s) missing: {', '.join(missing)}; "
            "clarification requested before any decision")
        return _finish(
            "needs_clarification", "missing_field",
            f"Cannot proceed: required field(s) missing "
            f"({', '.join(missing)}). A human must supply the value(s).",
            evidence_ids)

    failed = bool(issues) or bool(duplicates)
    for issue in issues:
        eid = f"validation:{issue}"
        register_evidence(eid, run_id, document_id)
        evidence_ids.append(eid)
    for dup in duplicates:
        eid = f"duplicate:{dup}"
        register_evidence(eid, run_id, document_id)
        evidence_ids.append(eid)

    payload = {
        "validation": "failed" if failed else "passed",
        "issues": issues,
        "duplicates": duplicates,
        "computed_total": check.get("computed_total"),
    }
    _send(make_message(
        "validator", "reviewer", "validator-fields", "complete",
        payload, evidence_ids, [], document_id, run_id))
    if failed:
        _tr("validation", "review", "validator",
            f"validation failed: {', '.join(issues + ['duplicate:' + d for d in duplicates])}"
            "; handed to reviewer")
    else:
        _tr("validation", "review", "validator",
            "validation passed (fields, totals, duplicates); "
            "draft review requested")

    # --- reviewer ---------------------------------------------------------
    ready, missing_results = reviewer_ready(messages)
    if not ready:
        _tr("review", "blocked", "orchestrator",
            f"reviewer blocked: missing {', '.join(missing_results)}")
        return _finish(
            "blocked", "reviewer_blocked_incomplete_evidence",
            "Reviewer cannot proceed without both specialist results.",
            evidence_ids)

    # Threshold gate: a total above the applicable approval threshold is
    # flagged for human review - it never rides the happy path to
    # "proposed" (same rubric as the single controller's needs_review).
    above_threshold = False
    if not failed and threshold is not None and record.get("total") is not None:
        try:
            above_threshold = (lab.money(str(record["total"]))
                               > lab.money(str(threshold)))
        except (ValueError, TypeError, ArithmeticError):
            above_threshold = True   # uncomparable total -> human review

    if failed:
        status = "needs_review"
        recommendation = (
            "Human review required: "
            + ", ".join(issues + [f"duplicate of {d}" for d in duplicates])
            + ". Nothing was approved.")
        _tr("review", "needs_review", "reviewer",
            "draft review complete; validation issues unresolved - "
            "proposal awaits human review (no approval performed)")
        stop_reason = "validation_failed"
    elif above_threshold:
        status = "needs_review"
        recommendation = (
            f"Invoice total {record.get('total')} "
            f"{record.get('currency')} exceeds approval threshold "
            f"{threshold} from {policy_ids[0]}; human approval chain "
            "required. Nothing was approved.")
        _tr("review", "needs_review", "reviewer",
            f"total {record.get('total')} above threshold {threshold}; "
            "flagged for human review (no approval performed)")
        stop_reason = "above_threshold"
    else:
        status = "proposed_awaiting_human_approval"
        recommendation = (
            f"Invoice {record.get('invoice_number')} for "
            f"{record.get('total')} {record.get('currency')} passes "
            f"validation; threshold {threshold} from {policy_ids[0]}. "
            "Proposed for human approval only.")
        _tr("review", "proposed_awaiting_human_approval", "reviewer",
            "draft review complete; proposal awaits human approval "
            "(no approval performed)")
        stop_reason = "review_complete"

    _send(make_message(
        "reviewer", "orchestrator", "reviewer-decision", "complete",
        {"proposal_status": status, "human_decision": "pending",
         "summary": recommendation},
        evidence_ids, [], document_id, run_id))

    return _finish(status, stop_reason, recommendation, evidence_ids)


# ===========================================================================
# T04 - disagreement resolution (no majority vote over hard failures)
# ===========================================================================

#: Authority order for source kinds: an approved, in-force policy beats an
#: old draft, and neither is beaten by "the newest webpage".
AUTHORITY_ORDER: tuple[str, ...] = ("approved_policy", "draft", "webpage")

FINDING_KINDS: tuple[str, ...] = ("validation", "policy", "wording")


class FindingError(ValueError):
    """A findings input was malformed."""


def _check_finding(f: Any, index: int) -> dict:
    if not isinstance(f, dict):
        raise FindingError(f"finding {index} must be a dict")
    for key in ("finding_id", "role", "kind", "source_id", "timestamp",
                "claim", "evidence_ids"):
        if key not in f:
            raise FindingError(f"finding {index} is missing {key!r}")
    if not isinstance(f["finding_id"], str) or not f["finding_id"]:
        raise FindingError(f"finding {index} needs a non-empty finding_id")
    if f["role"] not in SPECIALIST_ROLES:
        raise FindingError(
            f"finding {f['finding_id']}: unknown role {f['role']!r}")
    if f["kind"] not in FINDING_KINDS:
        raise FindingError(
            f"finding {f['finding_id']}: unknown kind {f['kind']!r}")
    if not isinstance(f["evidence_ids"], list) or not all(
            isinstance(x, str) for x in f["evidence_ids"]):
        raise FindingError(
            f"finding {f['finding_id']}: evidence_ids must be a list of strings")
    for key in ("source_id", "timestamp", "claim"):
        if not isinstance(f[key], str) or not f[key]:
            raise FindingError(
                f"finding {f['finding_id']}: {key} must be a non-empty string")
    return f


def resolve_findings(findings: list) -> dict:
    """Resolve a set of separate specialist findings (D07-T04).

    Findings stay SEPARATE: each keeps its own source_id + timestamp; they
    are never merged into one "consensus" blob. Resolution rules, in order:

      1. hard validation failure (e.g. TOTAL_MISMATCH) -> block_for_human_review.
         A2-to-1 vote can NEVER override a failed validation: there is no
         majority vote over hard failures.
      2. conflicting APPLICABLE approved policies -> human_review.
      3. any finding without evidence -> needs_clarification.
      4. wording findings -> rewrite_with_supported_wording.
      5. exactly one applicable approved policy -> adopt_authoritative_source
         (authority order, NOT recency: approved current > old draft, and the
         newest webpage is never authoritative).
      6. otherwise -> needs_clarification (nothing applicable to decide on).

    Returns decision, unresolved_conflicts (all open issues, kept separate),
    required_human_action (concise) and supporting_evidence_ids.
    """
    if not isinstance(findings, list):
        raise FindingError("findings must be a list")
    checked = [_check_finding(f, i) for i, f in enumerate(findings)]
    seen_ids: set[str] = set()
    for f in checked:
        if f["finding_id"] in seen_ids:
            raise FindingError(f"duplicate finding_id {f['finding_id']!r}")
        seen_ids.add(f["finding_id"])

    unresolved: list[dict] = []

    # rule 1: hard validation failure
    validation_failures = [f for f in checked
                           if f["kind"] == "validation"
                           and f.get("outcome") == "failed"]
    if validation_failures:
        unresolved.append({
            "kind": "validation_failure",
            "finding_ids": [f["finding_id"] for f in validation_failures],
            "source_ids": [f["source_id"] for f in validation_failures],
            "timestamps": [f["timestamp"] for f in validation_failures],
        })

    # policy findings, split by applicability + authority
    policy_findings = [f for f in checked if f["kind"] == "policy"]
    applicable_approved = [f for f in policy_findings
                           if f.get("applicable") is True
                           and f.get("authority") == "approved_policy"]
    approved_source_ids = sorted({f["source_id"] for f in applicable_approved})
    excluded_sources = [
        {"finding_id": f["finding_id"], "source_id": f["source_id"],
         "timestamp": f["timestamp"],
         "reason": ("not_applicable_as_of" if f.get("applicable") is not True
                    else f"authority_order:{f.get('authority')}")}
        for f in policy_findings
        if not (f.get("applicable") is True
                and f.get("authority") == "approved_policy")
    ]

    # rule 2: conflicting applicable approved policies
    conflict = len(approved_source_ids) >= 2
    if conflict:
        unresolved.append({
            "kind": "policy_conflict",
            "policy_ids": approved_source_ids,
            "finding_ids": [f["finding_id"] for f in applicable_approved],
            "timestamps": [f["timestamp"] for f in applicable_approved],
        })

    # rule 3: missing evidence
    no_evidence = [f for f in checked if not f["evidence_ids"]]
    if no_evidence:
        unresolved.append({
            "kind": "missing_evidence",
            "finding_ids": [f["finding_id"] for f in no_evidence],
            "source_ids": [f["source_id"] for f in no_evidence],
            "timestamps": [f["timestamp"] for f in no_evidence],
        })

    # rule 4: wording
    wording = [f for f in checked if f["kind"] == "wording"]
    if wording:
        unresolved.append({
            "kind": "wording",
            "finding_ids": [f["finding_id"] for f in wording],
            "source_ids": [f["source_id"] for f in wording],
            "timestamps": [f["timestamp"] for f in wording],
        })

    # decision by priority
    def _unique(ids: list[str]) -> list[str]:
        out: list[str] = []
        for i in ids:
            if i not in out:
                out.append(i)
        return out

    if validation_failures:
        decision = "block_for_human_review"
        supporting = _unique([e for f in validation_failures
                              for e in f["evidence_ids"]])
        action = ("Fix the failed validation before any decision; "
                  "no vote can override it.")
    elif conflict:
        decision = "human_review"
        supporting = _unique([e for f in applicable_approved
                              for e in f["evidence_ids"]])
        action = "A human must choose between conflicting applicable policies."
    elif no_evidence:
        decision = "needs_clarification"
        supporting = []
        action = ("Supply the missing evidence before deciding "
                  "(findings without sources cannot support a decision).")
    elif wording:
        decision = "rewrite_with_supported_wording"
        supporting = _unique([e for f in wording for e in f["evidence_ids"]])
        action = "Rewrite the wording so it matches the supported evidence."
    elif approved_source_ids:
        decision = "adopt_authoritative_source"
        supporting = _unique([e for f in applicable_approved
                              for e in f["evidence_ids"]])
        action = (f"Adopt {approved_source_ids[0]} (authority order, not "
                  "recency); human approval is still required before action.")
    else:
        decision = "needs_clarification"
        supporting = []
        action = "No applicable evidence found; a human must supply context."

    return {
        "decision": decision,
        "unresolved_conflicts": unresolved,
        "required_human_action": action,
        "supporting_evidence_ids": supporting,
        "excluded_sources": excluded_sources,
        "findings_kept_separate": [
            {"finding_id": f["finding_id"], "source_id": f["source_id"],
             "timestamp": f["timestamp"]} for f in checked],
    }


def disagreement_findings() -> list[dict]:
    """The D07-T04 disagreement fixture: policy A vs policy B + a hard
    TOTAL_MISMATCH from the validator. Findings stay separate."""
    return [
        {"finding_id": "f1", "role": "researcher", "kind": "policy",
         "source_id": "POL-APPROVAL-V2", "timestamp": "2026-11-11T09:00:00Z",
         "claim": "V2 is the in-force policy (threshold 5000.00).",
         "evidence_ids": ["POL-APPROVAL-V2#p1-s1.1"],
         "applicable": True, "authority": "approved_policy"},
        {"finding_id": "f2", "role": "researcher", "kind": "policy",
         "source_id": "POL-APPROVAL-V1", "timestamp": "2026-11-11T09:05:00Z",
         "claim": "The older V1 text should still govern this invoice.",
         "evidence_ids": ["POL-APPROVAL-V1#p1-s1.1"],
         "applicable": True, "authority": "approved_policy"},
        {"finding_id": "f3", "role": "validator", "kind": "validation",
         "source_id": "TOTAL_MISMATCH", "timestamp": "2026-11-11T09:06:00Z",
         "claim": "Stated total 120.00 != computed 119.00.",
         "evidence_ids": ["validation:TOTAL_MISMATCH"],
         "outcome": "failed"},
        {"finding_id": "f4", "role": "reviewer", "kind": "wording",
         "source_id": "review-note-1", "timestamp": "2026-11-11T09:07:00Z",
         "claim": "Say 'proposed' rather than 'approved' in the summary.",
         "evidence_ids": ["review:wording-v1"]},
    ]


# ===========================================================================
# T05 - sequential vs parallel runners (read-only ops, <= 2 workers)
# ===========================================================================

#: The ONLY ops the parallel runner may execute. Approval / ledger / payment
#: writes are deliberately absent and rejected at runtime.
PARALLEL_ALLOWED_OPS: tuple[str, ...] = ("policy_lookup", "duplicate_lookup")

TIMING_LABEL = ("simulated workloads (declared time.sleep delays); wall "
                "clock measured with time.perf_counter() - these are NOT "
                "model or network latencies")


class ParallelOpError(ValueError):
    """An op was rejected by the parallel/sequential runners."""


def _execute_op(op: dict) -> dict:
    """Execute one read-only op deterministically (validated by the tools
    dispatcher for policy lookup; business_key equality for duplicates)."""
    name = op.get("op")
    args = op.get("args") or {}
    if name == "policy_lookup":
        envelope = tools_module.dispatch({
            "id": f"call-{op.get('op_id')}",
            "name": "lookup_policy",
            "args": {"query": args.get("query", "")},
        })
        return {"op": name, "status": envelope["status"],
                "envelope": envelope}
    if name == "duplicate_lookup":
        document_id = args.get("document_id")
        doc = next((d for d in lab.load_documents("dev")
                    if d.get("doc_id") == document_id), None)
        if doc is None:
            return {"op": name, "status": "error",
                    "error_code": "not_found",
                    "message": f"no dev document {document_id!r}"}
        record = lab.extract(doc)
        duplicates = _duplicate_check(record)
        return {"op": name, "status": "ok",
                "record_doc_id": document_id,
                "duplicates": duplicates,
                "match_mode": "business_key equality (deterministic)"}
    return {"op": name, "status": "error", "error_code": "op_not_allowed",
            "message": f"op {name!r} not in {list(PARALLEL_ALLOWED_OPS)}"}


def _run_op(op: dict, worker: str) -> dict:
    """Run one op with its simulated delay, timeout handling and quarantine
    of late results. Returns the per-op result object."""
    if op.get("op") not in PARALLEL_ALLOWED_OPS:
        raise ParallelOpError(
            f"op {op.get('op')!r} is not read-only-allowed; "
            f"allowed: {list(PARALLEL_ALLOWED_OPS)}")
    delay = float(op.get("simulated_delay", 0.0))
    timeout_s = op.get("timeout_s")
    t0 = time.perf_counter()
    time.sleep(delay)                     # simulated workload

    if op.get("simulated_failure") == "timeout":
        # The op "ran past its timeout": its would-be payload is computed
        # but QUARANTINED - a late result is never fed back to the reviewer.
        late_payload = _execute_op(op)
        elapsed = time.perf_counter() - t0
        return {
            "op_id": op["op_id"], "op": op["op"], "worker": worker,
            "status": "timeout",
            "error_code": "simulated_timeout",
            "error": f"op exceeded timeout_s={timeout_s}",
            "result": None,
            "quarantined": True,
            "late_result": late_payload,
            "elapsed_s": elapsed,
            "simulated_delay": delay,
        }

    payload = _execute_op(op)
    elapsed = time.perf_counter() - t0
    status = "ok" if payload.get("status") == "ok" else "error"
    return {
        "op_id": op["op_id"], "op": op["op"], "worker": worker,
        "status": status,
        "error_code": payload.get("error_code"),
        "error": payload.get("message"),
        "result": payload,
        "quarantined": False,
        "elapsed_s": elapsed,
        "simulated_delay": delay,
    }


def run_sequential(ops: list) -> dict:
    """Run ops one after another on the main thread (D07-T05)."""
    if not isinstance(ops, list):
        raise ParallelOpError("ops must be a list")
    t0 = time.perf_counter()
    results = [_run_op(op, "main") for op in ops]
    total = time.perf_counter() - t0
    quarantined = [r for r in results if r["quarantined"]]
    return {
        "mode": "sequential",
        "max_workers": 1,
        "results": results,
        "quarantined": quarantined,
        "total_elapsed_s": total,
        "timing_label": TIMING_LABEL,
    }


def run_parallel(ops: list, *, max_workers: int = 2) -> dict:
    """Run ops with at most 2 worker threads (D07-T05).

    Results are returned in input order. Any op that exceeds its declared
    timeout is reported as timeout AND its late payload is quarantined - the
    reviewer never treats partial evidence as complete.
    """
    if not isinstance(ops, list):
        raise ParallelOpError("ops must be a list")
    if max_workers > 2:
        raise ParallelOpError(
            f"max_workers={max_workers} exceeds the cap of 2")
    t0 = time.perf_counter()
    if max_workers <= 1 or len(ops) <= 1:
        results = [_run_op(op, "main") for op in ops]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(
                lambda i_op: _run_op(i_op[1], f"t{(i_op[0] % max_workers) + 1}"),
                enumerate(ops)))
    total = time.perf_counter() - t0
    quarantined = [r for r in results if r["quarantined"]]
    return {
        "mode": "parallel",
        "max_workers": max_workers,
        "results": results,
        "quarantined": quarantined,
        "total_elapsed_s": total,
        "timing_label": TIMING_LABEL,
    }


def _signature(run: dict) -> list[dict]:
    """Result signature for equivalence checks (timings excluded)."""
    return [{"op_id": r["op_id"], "status": r["status"],
             "error_code": r["error_code"], "result": r["result"]}
            for r in run["results"]]


def compare_sequential_parallel(ops: list, *, repetitions: int = 3) -> dict:
    """Run both modes `repetitions` times, keeping EVERY individual timing,
    and check result equivalence across modes and repetitions (D07-T05)."""
    baseline: list | None = None
    diffs: list[dict] = []
    seq_total: list[float] = []
    par_total: list[float] = []
    seq_individual: list[list[float]] = []
    par_individual: list[list[float]] = []
    for i in range(repetitions):
        seq = run_sequential(ops)
        par = run_parallel(ops, max_workers=2)
        seq_total.append(seq["total_elapsed_s"])
        par_total.append(par["total_elapsed_s"])
        seq_individual.append([r["elapsed_s"] for r in seq["results"]])
        par_individual.append([r["elapsed_s"] for r in par["results"]])
        seq_sig = _signature(seq)
        par_sig = _signature(par)
        if baseline is None:
            baseline = seq_sig
        if seq_sig != baseline:
            diffs.append({"repetition": i, "mode": "sequential",
                          "reason": "result signature differs"})
        if par_sig != baseline:
            diffs.append({"repetition": i, "mode": "parallel",
                          "reason": "result signature differs"})
    return {
        "repetitions": repetitions,
        "equivalent": not diffs,
        "diffs": diffs,
        "sequential_total_timings_s": seq_total,
        "parallel_total_timings_s": par_total,
        "sequential_individual_timings_s": seq_individual,
        "parallel_individual_timings_s": par_individual,
        "max_workers": 2,
        "timing_label": TIMING_LABEL,
    }


def reviewer_gate(results: list) -> dict:
    """The reviewer's evidence gate for parallel batches: never proceed as
    if all evidence exists when a branch failed or timed out."""
    not_ok = [r["op_id"] for r in results if r["status"] != "ok"]
    return {
        "proceed": not not_ok,
        "missing_or_failed": not_ok,
        "note": ("reviewer does not proceed as if all evidence exists; "
                 "failed/timed-out branches are named explicitly"),
    }


# ===========================================================================
# T06 - framework adapter interface (shape-compatible, fixture-backed)
# ===========================================================================


def _tool_names(tool_specs: Any) -> list[str]:
    names: list[str] = []
    for spec in tool_specs or []:
        if isinstance(spec, str):
            names.append(spec)
        elif isinstance(spec, dict) and isinstance(spec.get("name"), str):
            names.append(spec["name"])
    return names


def _word_count(text: Any) -> int:
    return len(str(text).split()) if text else 0


class FixtureAdapter:
    """Deterministic offline adapter with the SAME generate() shape a live
    provider adapter would have. No network, no model, no keys."""

    def __init__(self, script: list[dict] | None = None,
                 name: str = "fixture-adapter"):
        self.name = name
        self._script = list(script) if script is not None else None
        self._turn = 0

    def generate(self, messages: Any, tools: Any, budget: int) -> dict:
        """Return {text, tool_calls, usage, error, termination}.

        tools: allowed tool specs (names). budget: how many tool calls this
        turn may request. Errors are returned, never raised, so a provider
        failure is always observable by the caller.
        """
        if not isinstance(messages, list) or not all(
                isinstance(m, dict) for m in messages):
            return {"text": None, "tool_calls": [],
                    "usage": {"input_words": 0, "output_words": 0,
                              "unit": "words", "adapter": self.name},
                    "error": "invalid_messages",
                    "termination": "error"}
        names = _tool_names(tools)
        input_words = sum(_word_count(m.get("content")) for m in messages)

        if self._script is not None and self._turn < len(self._script):
            planned = dict(self._script[self._turn])
            self._turn += 1
            text = planned.get("text")
            requested = planned.get("tool_calls") or []
            error = planned.get("error")
        else:
            text, requested, error = self._default(messages, names)

        tool_calls: list[dict] = []
        if error is None:
            for tc in requested:
                if tc.get("name") not in names:
                    error = (f"tool_not_allowed: {tc.get('name')!r} not in "
                             f"{names}")
                    break
                tool_calls.append({"id": str(tc.get("id") or
                                             f"call-{len(tool_calls) + 1}"),
                                   "name": tc["name"],
                                   "args": dict(tc.get("args") or {})})
            if error is None and tool_calls and len(tool_calls) > max(budget, 0):
                error = (f"budget_exhausted: requested {len(tool_calls)} "
                         f"call(s), budget={budget}")

        if error:
            termination = "error"
            tool_calls = []
        elif tool_calls:
            termination = "tool_calls_requested"
        else:
            termination = "stop"

        return {
            "text": text,
            "tool_calls": tool_calls,
            "usage": {"input_words": input_words,
                      "output_words": _word_count(text),
                      "unit": "words", "adapter": self.name},
            "error": error,
            "termination": termination,
        }

    def _default(self, messages: list[dict], names: list[str]):
        """Deterministic behaviour: look up policy once, then summarize."""
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        last = messages[-1] if messages else {}
        if has_tool_result:
            n = sum(1 for m in messages if m.get("role") == "tool")
            return (f"Fixture summary: {n} tool result(s) received. "
                    "No action taken; human approval is required before any "
                    "step proceeds.", [], None)
        if "lookup_policy" in names and last.get("role") == "user":
            query = str(last.get("content") or "")
            return (None,
                    [{"id": f"call-{len(messages)}",
                      "name": "lookup_policy", "args": {"query": query}}],
                    None)
        return ("Nothing to look up; no action taken.", [], None)


def generate(messages: Any, tools: Any, budget: int, *,
             adapter: Any = None) -> dict:
    """The D07-T06 provider interface: generate(messages, tools, budget).

    Works the same for the offline FixtureAdapter and (when installed and
    credentialed) a live adapter - the caller always gets
    {text, tool_calls, usage, error, termination} and always re-validates
    tool requests before execution.
    """
    active = adapter if adapter is not None else FixtureAdapter()
    return active.generate(messages, tools, budget)


def run_offline_tool_loop(user_text: str, *,
                          allowed_tools: tuple[str, ...] = ("lookup_policy",),
                          budget: int = 3,
                          adapter: Any = None) -> dict:
    """Offline simulation of the full loop: generate -> VALIDATED dispatch ->
    tool result -> generate final. This is an offline_simulation only; a
    live claim would require a real provider performing the same loop."""
    active = adapter if adapter is not None else FixtureAdapter()
    tool_specs = [{"name": n} for n in allowed_tools]
    messages: list[dict] = [{"role": "user", "content": user_text}]
    trace: dict[str, Any] = {
        "mode": "offline_simulation",
        "adapter": getattr(active, "name", type(active).__name__),
        "turns": [],
        "tool_requests": [],
        "tool_results": [],
        "termination": None,
    }
    used = 0
    max_turns = budget + 2
    for turn in range(max_turns):
        remaining = budget - used
        response = active.generate(messages, tool_specs, remaining)
        trace["turns"].append({"turn": turn, "response": response})
        if response["error"]:
            trace["termination"] = "error"
            trace["error"] = response["error"]
            break
        if not response["tool_calls"]:
            trace["termination"] = "stop"
            break
        for call in response["tool_calls"]:
            # boundary 2 (tool permission + tool-result validation):
            # permission check FIRST, then the dispatcher validates args.
            if call["name"] not in allowed_tools:
                trace["tool_requests"].append(
                    {**call, "executed": False,
                     "rejection": "tool_not_allowed"})
                trace["termination"] = "error"
                break
            trace["tool_requests"].append({**call, "executed": True})
            envelope = tools_module.dispatch({
                "id": call["id"], "name": call["name"],
                "args": call["args"],
            })
            used += 1
            trace["tool_results"].append(
                {"call_id": call["id"], "envelope": envelope})
            messages.append({"role": "assistant",
                             "content": response.get("text") or "",
                             "tool_calls": response["tool_calls"]})
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(envelope, sort_keys=True)})
        else:
            continue
        break
    else:
        trace["termination"] = "max_turns"

    trace["messages"] = messages
    trace["usage"] = {"tool_calls_used": used, "budget": budget,
                      "turns": len(trace["turns"]), "unit": "counts"}
    return trace
