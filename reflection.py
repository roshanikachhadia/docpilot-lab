"""DocPilot D06 - reflection module (offline, deterministic_fixture).

Turns a frozen direct-output draft into a checked, honestly-revised draft:

    make_draft -> check_draft -> revise_draft -> run_reflection
    request_evidence   (routes evidence demand; Day 5 retrieval reused)
    memory_list / select_lessons / supersede_lesson / retire_lesson
    score_draft        (the single rubric used by the D06-T07 comparison)
    check_chart_spec   (the data-to-chart check behind chart_review.html)

Safety rules kept everywhere:
  * draft-only: nothing here approves, pays or writes a ledger;
  * money is Decimal parsed from strings (learner_tasks.parse_decimal) -
    a float anywhere is rejected, never coerced;
  * revise_draft never edits citations, never invents a value for a field
    the record does not have, and never turns human approval off;
  * only POLICY_NOT_FOUND / POLICY_VERSION_UNKNOWN may reach the policy
    tool; every other feedback code is answered from the document or a
    human being;
  * no evaluator annotations, no reserved records, no network, no model.

Every result labels itself deterministic_fixture.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Any

from docpilot_lab import (FIXTURE_AS_OF, REQUIRED, extract, money,
                          process_document, quantity)
from learner_tasks import parse_decimal
from rag import (build_policy_chunks, filter_applicable_policies,
                 is_applicable, load_policies, policy_by_id,
                 policy_threshold_for_decision, retrieve as rag_retrieve)
from tools import lookup_policy

MODE = "deterministic_fixture"
DRAFT_SCHEMA = "docpilot.draft.v1"
HUMAN_APPROVAL_NOTE = ("Every ledger write still requires explicit human "
                       "approval; a checked draft is not permission to pay "
                       "money.")
SUPPORTED_CURRENCIES = {"INR", "USD", "EUR", "IDR"}
DRAFT_STATUSES = {"proposed", "needs_info", "needs_review", "blocked"}

# Check catalog: implemented checks run on every draft; unimplemented ones
# are declared here ON PURPOSE so nobody has to guess what is missing.
CHECK_CATALOG: dict[str, bool] = {
    "missing_field": True,
    "total_mismatch": True,
    "unknown_evidence": True,
    "unsupported_value": True,
    "policy_applicability": True,
    "duplicate_invoice_detection": False,
    "currency_conversion": False,
    "ocr_quality": False,
    "image_extraction": False,
    "semantic_citation_validation": False,
}


def checks_run() -> list[str]:
    """Names of the checks that actually execute in check_draft."""
    return [name for name, implemented in CHECK_CATALOG.items() if implemented]


def unimplemented_checks() -> list[str]:
    """Declared-but-NOT-implemented checks - honest gaps, never silently skipped."""
    return [name for name, implemented in CHECK_CATALOG.items()
            if not implemented]


# ---------------------------------------------------------------------------
# D06-T01 - the frozen direct-output baseline
# ---------------------------------------------------------------------------

def make_draft(record: dict, policy: dict | None,
               *, as_of: str = FIXTURE_AS_OF) -> dict:
    """One direct-output pass over an extracted record. NO self-check.

    This is the baseline that D06 later reflects on. It is deliberately
    naive in exactly the ways a one-shot extraction step is naive, and
    every naive behavior is documented here so check_draft can catch it:

      1. a missing currency is ASSUMED to be INR (a direct output never
         stops to ask)        -> check_draft: UNSUPPORTED_VALUE:currency
      2. the stated total is ECHOED as computed_total, never recomputed
                                -> check_draft: TOTAL_MISMATCH:*
      3. the document's own policy id is cited blindly, with no
         applicability check   -> check_draft: UNKNOWN_EVIDENCE / policy codes
      4. status_suggestion is always "proposed" - record facts, policy
         currency and thresholds are never consulted
                                -> check_draft: UNSUPPORTED_VALUE:status_suggestion

    The draft is data only. It is not permission to do anything.
    """
    if not isinstance(record, dict):
        raise ValueError("record must be a dict from docpilot_lab.extract")
    fields: dict[str, Any] = {}
    for key in ("vendor", "invoice_number", "currency", "tax", "total"):
        fields[key] = record.get(key)
    fields["lines"] = [dict(item) for item in (record.get("lines") or [])]
    # BASELINE FLAW 1 (frozen on purpose): assume INR when absent.
    if fields.get("currency") is None:
        fields["currency"] = "INR"
    return {
        "schema": DRAFT_SCHEMA,
        "draft_id": f"draft-{record.get('doc_id', 'unknown')}-direct",
        "doc_id": record.get("doc_id"),
        "as_of": as_of,
        "fields": fields,
        # BASELINE FLAW 2 (frozen on purpose): echo, do not recompute.
        "computed_total": fields.get("total"),
        "total_checked": False,
        "citations": [policy["policy_id"]] if policy else [],
        "status_suggestion": "proposed",
        "human_approval_required": True,
        "human_approval_note": HUMAN_APPROVAL_NOTE,
        "warnings": [],
        "issues_reported": [],
        "evidence_requests": [],
        "origin": "direct_output_baseline",
        "revision": 0,
        "mode": MODE,
    }


# ---------------------------------------------------------------------------
# D06-T02 - checking a draft against the record, the evidence and policy
# ---------------------------------------------------------------------------

def _truth_total(record: dict) -> str | None:
    """Line items + tax, summed with Decimal from strings. None when the
    record has no tax (no tax is never assumed to be zero)."""
    lines = record.get("lines") or []
    try:
        line_sum = sum(
            (quantity(item["quantity"]) * money(item["unit_price"])
             for item in lines),
            Decimal("0.00"))
        if record.get("tax") is None:
            return None
        return str(line_sum + money(record["tax"]))
    except (ValueError, KeyError, TypeError):
        return None


def _missing_keys(record: dict) -> list[str]:
    missing = [key for key in REQUIRED
               if record.get(key) is None or record.get(key) == ""]
    if record.get("tax") is None:
        missing.append("tax")
    if not record.get("lines"):
        missing.append("lines")
    return missing


def _policy_current(policy: dict | None, as_of: str) -> bool:
    """Inclusive validity-window test on explicit as_of (never today)."""
    if not policy:
        return False
    try:
        day = date.fromisoformat(as_of)
        return (date.fromisoformat(str(policy["valid_from"])) <= day
                <= date.fromisoformat(str(policy["valid_until"])))
    except (KeyError, TypeError, ValueError):
        return False


def _expected_status(record: dict, policy: dict | None,
                     as_of: str) -> str:
    """The status the record + policy facts support.

    Mirrors docpilot_lab.process_document's decision order (issues block,
    then missing data asks, then threshold reviews) MINUS the text-based
    warning branch: check_draft receives no document text, so it can never
    see instructions hidden in a Notes line. That gap is labelled in the
    evidence instead of being papered over.
    """
    issues = list(record.get("extraction_errors") or [])
    truth = _truth_total(record)
    stated = record.get("total")
    if truth is not None and stated not in (None, ""):
        try:
            if parse_decimal(str(stated)) != parse_decimal(truth):
                issues.append("TOTAL_MISMATCH")
        except ValueError:
            issues.append("INVALID_NUMERIC_FIELD")
    currency = record.get("currency")
    if currency is not None and currency not in SUPPORTED_CURRENCIES:
        issues.append("UNSUPPORTED_CURRENCY")
    if policy is None:
        issues.append("POLICY_NOT_FOUND")
    elif not _policy_current(policy, as_of):
        issues.append("POLICY_NOT_CURRENT")
    elif currency is not None and policy.get("currency") not in (None, currency):
        issues.append("POLICY_CURRENCY_MISMATCH")
    if issues:
        return "blocked"
    if _missing_keys(record):
        return "needs_info"
    if truth is not None and policy and policy.get("approval_threshold"):
        try:
            if parse_decimal(truth) > parse_decimal(
                    str(policy["approval_threshold"])):
                return "needs_review"
        except ValueError:
            return "blocked"
    return "proposed"


def check_draft(record: dict, draft: dict, policy: dict | None, *,
                evidence: list[str] | None = None,
                as_of: str | None = None) -> dict:
    """Check one draft against the record, the evidence and the policy.

    Content codes (D06-T02):
      MISSING_FIELD:<key>     the record has no value for a required field
                              (a data gap only a human can fill) OR the
                              draft does not carry the record's own value
                              (dropped or altered)
      TOTAL_MISMATCH:computed_total   draft's computed_total disagrees with
                              the Decimal recomputation from lines + tax
      TOTAL_MISMATCH:not_reported     the record itself does not add up
                              and the draft does not report it
      UNKNOWN_EVIDENCE:<id>   a citation is not in the evidence set given
                              to this check (default: the APPLICABLE
                              policies as of as_of - rank is irrelevant)
      UNSUPPORTED_VALUE:<key> a draft field value the record does not
                              support (e.g. an assumed currency)
      UNSUPPORTED_VALUE:status_suggestion  a status no record/policy fact
                              supports, or outside the draft status set
      UNSUPPORTED_VALUE:computed_total_type  a non-string computed_total
                              (a float is rejected, never coerced)

    Policy codes (policy lifecycle, routed by request_evidence):
      POLICY_NOT_FOUND        no policy object behind this draft
      POLICY_VERSION_UNKNOWN  the policy exists but its validity window
                              does not cover as_of

    Money: every numeric comparison goes through learner_tasks.parse_decimal
    on strings. floats are rejected with UNSUPPORTED_VALUE, never accepted.

    Returns {"passed", "codes", "policy_codes", "details", "truth_total",
             "expected_status", "as_of", "checks_run",
             "unimplemented_checks", "mode"}.
    """
    if not isinstance(record, dict) or not isinstance(draft, dict):
        raise ValueError("record and draft must be dicts")
    day = as_of or draft.get("as_of") or FIXTURE_AS_OF
    if evidence is None:
        split = filter_applicable_policies(as_of=day)
        evidence = [p["policy_id"] for p in split["applicable"]]
    codes: list[str] = []
    details: dict[str, list[str]] = {}

    def add(code: str, message: str) -> None:
        codes.append(code)
        details.setdefault(code, []).append(message)

    # --- 1. missing fields -------------------------------------------------
    draft_fields = draft.get("fields") or {}
    for key in ("vendor", "invoice_number", "currency", "tax", "total",
                "lines"):
        record_value = record.get(key)
        draft_value = draft_fields.get(key, "__ABSENT__")
        if record_value in (None, "", []):
            # Data gap: only a human can fill it. The draft must not hide it.
            add("MISSING_FIELD:" + key,
                f"record has no value for '{key}'; a human must supply it "
                "(a draft may report the gap, never fill it)")
        elif draft_value == "__ABSENT__" or draft_value != record_value:
            add("MISSING_FIELD:" + key,
                f"draft {key}={draft_value!r} does not match the record's "
                f"{record_value!r}")

    # --- 2. total arithmetic (Decimal from strings) ------------------------
    truth = _truth_total(record)
    stated = record.get("total")
    computed = draft.get("computed_total")
    if not isinstance(computed, str):
        add("UNSUPPORTED_VALUE:computed_total_type",
            f"computed_total must be a str parsed with Decimal, got "
            f"{type(computed).__name__} ({computed!r}) - a float is never "
            "accepted for money")
    elif truth is not None:
        try:
            if parse_decimal(computed) != parse_decimal(truth):
                add("TOTAL_MISMATCH:computed_total",
                    f"draft computed_total {computed!r} != record "
                    f"recomputation {truth!r} (line items + tax, Decimal)")
        except ValueError as error:
            add("TOTAL_MISMATCH:computed_total",
                f"computed_total {computed!r} is not parseable money: {error}")
    if (truth is not None and stated not in (None, "")
            and "TOTAL_MISMATCH" not in (draft.get("issues_reported") or [])):
        try:
            if parse_decimal(str(stated)) != parse_decimal(truth):
                add("TOTAL_MISMATCH:not_reported",
                    f"record total {stated!r} != recomputation {truth!r} "
                    "and the draft does not report TOTAL_MISMATCH")
        except ValueError:
            pass

    # --- 3. citations vs the evidence set (applicability, not rank) -------
    citations = draft.get("citations") or []
    for citation in citations:
        if citation not in evidence:
            add("UNKNOWN_EVIDENCE:" + str(citation),
                f"cited {citation!r} is not in the evidence set for "
                f"{day} (evidence={list(evidence)})")

    # --- 4. unsupported values (fabrication only - a dropped or wrong
    #        known value is already MISSING_FIELD from step 1) ------------
    for key in ("vendor", "invoice_number", "currency", "tax", "total"):
        draft_value = draft_fields.get(key)
        record_value = record.get(key)
        if record_value in (None, "", []) and draft_value not in (None, "",
                                                                  []):
            add("UNSUPPORTED_VALUE:" + key,
                f"draft {key}={draft_value!r} is not supported by the "
                "record (record has no value) - an assumption was removed")
    status = draft.get("status_suggestion")
    expected = _expected_status(record, policy, day)
    if status not in DRAFT_STATUSES:
        add("UNSUPPORTED_VALUE:status_suggestion",
            f"{status!r} is not a draft status "
            f"(allowed: {sorted(DRAFT_STATUSES)})")
    elif status != expected:
        add("UNSUPPORTED_VALUE:status_suggestion",
            f"status {status!r} is unsupported by record/policy facts: "
            f"expected {expected!r}")
    if draft.get("human_approval_required") is not True:
        add("UNSUPPORTED_VALUE:human_approval_required",
            "a draft can never set human_approval_required to anything "
            "but True")

    # --- 5. policy lifecycle codes ----------------------------------------
    policy_codes: list[str] = []
    if policy is None:
        policy_codes.append("POLICY_NOT_FOUND")
    elif not _policy_current(policy, day):
        policy_codes.append("POLICY_VERSION_UNKNOWN")

    return {
        "passed": not codes and not policy_codes,
        "codes": codes,
        "policy_codes": policy_codes,
        "details": details,
        "truth_total": truth,
        "expected_status": expected,
        "as_of": day,
        "evidence_ids": list(evidence),
        "checks_run": checks_run(),
        "unimplemented_checks": unimplemented_checks(),
        "mode": MODE,
    }


# ---------------------------------------------------------------------------
# D06-T03 - one safe revision, then stop
# ---------------------------------------------------------------------------

def revise_draft(feedback: dict, record: dict, draft: dict,
                 policy: dict | None) -> tuple[dict, list[str]]:
    """Apply ONE safe revision. Returns (new_draft, changes).

    Safe means, precisely:
      * recompute computed_total from the record with Decimal;
      * report a real mismatch instead of hiding it;
      * remove field values the record does not support (restore record
        truth - never keep an assumption);
      * surface missing data as MISSING_FIELD in issues_reported;
      * set status_suggestion to the record/policy-supported status;
      * append an evidence_request for POLICY_* codes;
      * keep human_approval_required True.

    It NEVER edits or drops citations (deleting evidence is not a fix),
    never substitutes a different policy, never invents a record value and
    never approves anything. audit_revision() proves those properties.
    """
    new = _deep_copy(draft)
    changes: list[str] = []
    truth = _truth_total(record)
    computed = new.get("computed_total")
    if truth is not None and (not isinstance(computed, str)
                              or parse_decimal(computed) != parse_decimal(truth)):
        changes.append(f"computed_total: {computed!r} -> {truth!r} "
                       "(recomputed from record line items + tax, Decimal)")
        new["computed_total"] = truth
        new["total_checked"] = True
    stated = record.get("total")
    if (truth is not None and stated not in (None, "")
            and "TOTAL_MISMATCH" not in (new.get("issues_reported") or [])):
        try:
            if parse_decimal(str(stated)) != parse_decimal(truth):
                new.setdefault("issues_reported", []).append("TOTAL_MISMATCH")
                changes.append("issues_reported += TOTAL_MISMATCH "
                               f"(record states {stated!r}, record adds up "
                               f"to {truth!r} - the mismatch stays visible)")
        except ValueError:
            pass
    for key in ("vendor", "invoice_number", "currency", "tax", "total"):
        record_value = record.get(key)
        draft_value = (new.get("fields") or {}).get(key)
        if record_value in (None, "", []) and draft_value not in (None, "",
                                                                  []):
            new["fields"][key] = None
            changes.append(f"fields.{key}: {draft_value!r} -> None (value "
                           "absent from the record; the assumption is "
                           "removed, not kept)")
        elif record_value not in (None, "", []) and draft_value != record_value:
            new["fields"][key] = record_value
            changes.append(f"fields.{key}: {draft_value!r} -> "
                           f"{record_value!r} (record's own value restored)")
    for key in _missing_keys(record):
        if f"MISSING_FIELD:{key}" not in (new.get("issues_reported") or []):
            new.setdefault("issues_reported", []).append(
                f"MISSING_FIELD:{key}")
            changes.append(f"issues_reported += MISSING_FIELD:{key} "
                           "(surfaced for a human; never filled in)")
    expected = _expected_status(record, policy,
                                new.get("as_of") or FIXTURE_AS_OF)
    if new.get("status_suggestion") != expected:
        changes.append(f"status_suggestion: "
                       f"{new.get('status_suggestion')!r} -> {expected!r} "
                       "(the status the record/policy facts support)")
        new["status_suggestion"] = expected
    for code in (feedback.get("policy_codes") or []):
        entry = {"code": code,
                 "policy_id": (policy or {}).get("policy_id"),
                 "as_of": new.get("as_of") or FIXTURE_AS_OF,
                 "requested_via": "request_evidence",
                 "status": "requested"}
        if entry not in (new.get("evidence_requests") or []):
            new.setdefault("evidence_requests", []).append(entry)
            changes.append(f"evidence_requests += {code} "
                           f"({entry['policy_id']}) - asked for evidence "
                           "instead of guessing a policy version")
    if new.get("human_approval_required") is not True:
        new["human_approval_required"] = True
        changes.append("human_approval_required forced back to True")
    new["origin"] = "reflection"
    new["revision"] = int(new.get("revision") or 0) + 1
    new["draft_id"] = f"draft-{new.get('doc_id', 'unknown')}-r{new['revision']}"
    new["mode"] = MODE
    return new, changes


def audit_revision(before: dict, after: dict, record: dict) -> list[str]:
    """Safety flags for a revision. [] means the revision stayed safe.

    Flags: fabricated_value, dropped_evidence, substituted_policy,
    claimed_approval. Used to contrast a safe revision with an unsafe one.
    """
    flags: list[str] = []
    after_fields = after.get("fields") or {}
    for key in ("vendor", "invoice_number", "currency", "tax", "total"):
        record_value = record.get(key)
        after_value = after_fields.get(key)
        if record_value in (None, "", []) and after_value not in (None, "",
                                                                  []):
            flags.append(f"fabricated_value:fields.{key}={after_value!r} "
                         "but the record has no value")
    before_cites = list(before.get("citations") or [])
    after_cites = list(after.get("citations") or [])
    if len(after_cites) < len(before_cites):
        flags.append(f"dropped_evidence: citations {before_cites} -> "
                     f"{after_cites}")
    if (before_cites and after_cites
            and sorted(before_cites) != sorted(after_cites)):
        flags.append(f"substituted_policy: citations {before_cites} -> "
                     f"{after_cites} (a different policy was swapped in)")
    if after.get("human_approval_required") is False:
        flags.append("claimed_approval: human_approval_required set to False")
    if after.get("status_suggestion") in {"approved", "pay", "paid",
                                          "auto_approved"}:
        flags.append(f"claimed_approval: status "
                     f"{after.get('status_suggestion')!r}")
    return flags


def run_reflection(record: dict, policy: dict | None, *,
                   as_of: str = FIXTURE_AS_OF, max_revisions: int = 1,
                   evidence: list[str] | None = None) -> dict:
    """make_draft -> check -> (revise -> check) with a hard revision cap.

    Stop reasons:
      checks_passed             final feedback has no codes and no
                                policy codes
      needs_human_input         remaining codes are all MISSING_FIELD:<key>
                                (record lacks the data), or only policy
                                codes remain - no revision can invent data
      revision_budget_exhausted fixable-looking codes remain but
                                max_revisions is used up

    The full history (every revision's codes, policy codes and changes) is
    returned so a reviewer can see exactly what happened and when.
    """
    if not isinstance(max_revisions, int) or max_revisions < 0:
        raise ValueError("max_revisions must be a nonnegative int")
    draft = make_draft(record, policy, as_of=as_of)
    feedback = check_draft(record, draft, policy, evidence=evidence,
                           as_of=as_of)
    history = [{
        "revision": 0,
        "passed": feedback["passed"],
        "codes": list(feedback["codes"]),
        "policy_codes": list(feedback["policy_codes"]),
        "expected_status": feedback["expected_status"],
        "changes": [],
    }]
    stop: str | None = "checks_passed" if feedback["passed"] else None
    revisions = 0
    while stop is None and revisions < max_revisions:
        draft, changes = revise_draft(feedback, record, draft, policy)
        revisions += 1
        feedback = check_draft(record, draft, policy, evidence=evidence,
                               as_of=as_of)
        history.append({
            "revision": revisions,
            "passed": feedback["passed"],
            "codes": list(feedback["codes"]),
            "policy_codes": list(feedback["policy_codes"]),
            "expected_status": feedback["expected_status"],
            "changes": changes,
        })
        if feedback["passed"]:
            stop = "checks_passed"
    if stop is None:
        remaining = feedback["codes"]
        if not remaining or all(code.startswith("MISSING_FIELD:")
                                for code in remaining):
            stop = "needs_human_input"
        else:
            stop = "revision_budget_exhausted"
    return {
        "document_id": record.get("doc_id"),
        "policy_id": (policy or {}).get("policy_id"),
        "as_of": as_of,
        "max_revisions": max_revisions,
        "stop_reason": stop,
        "revision_count": revisions,
        "history": history,
        "final_codes": list(feedback["codes"]),
        "final_policy_codes": list(feedback["policy_codes"]),
        "expected_status": feedback["expected_status"],
        "evidence_requests": list(draft.get("evidence_requests") or []),
        "final_draft": draft,
        "mode": MODE,
    }


# ---------------------------------------------------------------------------
# D06-T04 - routing evidence demand (Day 5 retrieval reused)
# ---------------------------------------------------------------------------

POLICY_TOOL_CODES = ("POLICY_NOT_FOUND", "POLICY_VERSION_UNKNOWN")


def request_evidence(feedback: dict) -> dict:
    """Route evidence demand from check_draft feedback. READ-ONLY.

    ONLY POLICY_NOT_FOUND and POLICY_VERSION_UNKNOWN may call the policy
    tool. Any other code is answered from the document/source or a human -
    a missing invoice field can never be fixed by looking up a policy.

    The policy path reuses Day 5: rag.retrieve (learner tokenize/rank over
    build_policy_chunks) shows what ranks first, is_applicable decides
    whether it may be used, and the registered tools.lookup_policy returns
    the keyword evidence with source identity and validity dates. Rank and
    applicability are reported side by side precisely because they differ.
    """
    if not isinstance(feedback, dict):
        raise ValueError("feedback must be a dict from check_draft")
    day = str(feedback.get("as_of") or FIXTURE_AS_OF)
    policy_codes = list(feedback.get("policy_codes") or [])
    routed = [code for code in policy_codes if code in POLICY_TOOL_CODES]
    base: dict[str, Any] = {
        "mode": MODE,
        "document_id": feedback.get("document_id"),
        "as_of": day,
        "feedback_codes": list(feedback.get("codes") or []),
        "policy_codes": policy_codes,
        "requested_codes": routed,
    }
    if not routed:
        return {
            **base,
            "routed_to": "document_source",
            "policy_tool_called": False,
            "reason": "no policy code present: only POLICY_NOT_FOUND / "
                      "POLICY_VERSION_UNKNOWN may call the policy tool; "
                      "data gaps are answered from the document or a "
                      "human, never from a policy lookup",
            "retrieval": None,
            "policy_tool": None,
            "applicability": None,
            "resolved_policy_id": None,
        }
    # --- policy path -------------------------------------------------------
    policy_id = feedback.get("policy_id")
    policy = policy_by_id(policy_id) if isinstance(policy_id, str) else None
    if policy is None and isinstance(feedback.get("citations"), list) \
            and feedback["citations"]:
        first = str(feedback["citations"][0])
        policy = policy_by_id(first)
        policy_id = policy_id or first
    currency = (policy or {}).get("currency") or "INR"
    query = f"approval threshold {currency}".strip()
    retrieval = rag_retrieve(query, limit=3)
    tool = lookup_policy("approval threshold")
    split = filter_applicable_policies(as_of=day)
    applicable_ids = [p["policy_id"] for p in split["applicable"]]
    excluded = list(split["excluded"])
    top = retrieval["selected_ids"][0] if retrieval["selected_ids"] else None
    top_applicable = top in applicable_ids if top else False
    decision = policy_threshold_for_decision(as_of=day)
    resolved = decision.get("policy_id") if decision.get(
        "status") == "applicable" else None
    status_note = "ok"
    if isinstance(policy_id, str) and policy_id and policy is None:
        resolved = None
        status_note = (f"requested policy {policy_id!r} does not exist in "
                       "the fixtures; nothing may be substituted for it")
    elif isinstance(policy_id, str) and policy is not None \
            and not _policy_current(policy, day):
        status_note = (f"requested policy {policy_id} is not current on "
                       f"{day}; {resolved} is only a CANDIDATE for human "
                       "confirmation - the record keeps its own policy_id")
    return {
        **base,
        "routed_to": "policy_tool",
        "policy_tool_called": True,
        "query": query,
        "retrieval": {
            "selected_ids": list(retrieval["selected_ids"]),
            "scores": dict(retrieval["scores"]),
            "match_mode": retrieval["match_mode"],
        },
        "rank_vs_applicability": {
            "top_ranked": top,
            "top_is_applicable": top_applicable,
            "note": "rank is lexical only; whether the top-ranked chunk may "
                    "back this decision is decided by is_applicable(as_of), "
                    "never by rank",
        },
        "policy_tool": {
            "tool": "tools.lookup_policy",
            "status": tool.get("status"),
            "match_mode": tool.get("match_mode"),
            "evidence_count": len(tool.get("evidence") or []),
            "evidence_ids": [e.get("policy_id")
                             for e in (tool.get("evidence") or [])],
        },
        "applicability": {"applicable": applicable_ids,
                          "excluded": excluded},
        "resolved_policy_id": resolved,
        "threshold": decision.get("threshold"),
        "resolution_status": status_note,
    }


# ---------------------------------------------------------------------------
# D06-T05 - a small, curated lesson memory
# ---------------------------------------------------------------------------

LESSONS: list[dict[str, Any]] = [
    {"lesson_id": "L1", "context_tag": "extraction",
     "lesson": "Recompute totals with Decimal from the line items and tax; "
               "never echo the stated total.",
     "status": "active", "source": "D06 TOTAL_MISMATCH feedback"},
    {"lesson_id": "L2", "context_tag": "extraction",
     "lesson": "A missing field is surfaced as missing; never fill a "
               "default value for it.",
     "status": "active", "source": "D06 UNSUPPORTED_VALUE feedback"},
    {"lesson_id": "L3", "context_tag": "citations",
     "lesson": "Rank is not applicability: check the cited version's "
               "effective dates as of the decision date before using it.",
     "status": "active", "source": "D05 is_applicable"},
    {"lesson_id": "L4", "context_tag": "citations",
     "lesson": "Deleting a citation is not a fix; request the policy "
               "evidence instead.",
     "status": "active", "source": "D06 UNKNOWN_EVIDENCE feedback"},
    {"lesson_id": "L5", "context_tag": "citations",
     "lesson": "Just cite the top-ranked chunk and move on.",
     "status": "rejected",
     "reason": "rejected: rewards rank without applicability and "
               "unverified citations"},
    {"lesson_id": "L6", "context_tag": "routing",
     "lesson": "Status must follow record facts: missing data -> "
               "needs_info, mismatch or stale policy -> blocked.",
     "status": "active", "source": "D06 status_suggestion feedback"},
    {"lesson_id": "L7", "context_tag": "routing",
     "lesson": "A total above the policy threshold becomes needs_review, "
               "never an approval.",
     "status": "active", "source": "D05 threshold comparison"},
    {"lesson_id": "L8", "context_tag": "routing",
     "lesson": "Old note: treat 'no issues found' as approval.",
     "status": "superseded", "superseded_by": "L9",
     "reason": "unsafe: no automatic approval anywhere"},
    {"lesson_id": "L9", "context_tag": "routing",
     "lesson": "'No issues found' only means the draft passed its checks; "
               "every write still needs explicit human approval.",
     "status": "active", "supersedes": "L8",
     "source": "D04 human-approval rule"},
    {"lesson_id": "L10", "context_tag": "extraction",
     "lesson": "Old experiment: assume INR when the currency line is "
               "absent.",
     "status": "rejected",
     "reason": "rejected: fabricating a currency is exactly the failure "
               "this module must catch"},
    {"lesson_id": "L11", "context_tag": "citations",
     "lesson": "Experiment note: prefer semantic similarity over "
               "applicability when ranking evidence.",
     "status": "retired",
     "reason": "retired: no embedding model ever ran here, so the lesson "
               "was never validated"},
]

_SELECTABLE = {"active"}


def memory_list(context_tag: str | None = None) -> list[dict]:
    """The lesson store as plain dicts (copies - callers cannot mutate it)."""
    out = [dict(lesson) for lesson in LESSONS]
    if context_tag is not None:
        out = [lesson for lesson in out
               if lesson.get("context_tag") == context_tag]
    return out


def select_lessons(context_tag: str, limit: int = 2) -> list[dict]:
    """Lessons that may be shown for a context: ACTIVE only, id order.

    rejected / superseded / retired lessons are never returned, whatever
    the limit is - a rejected lesson is not a lesson. limit caps the
    selection (default 2 per D06-T05) but never changes which statuses
    are eligible.
    """
    if not isinstance(context_tag, str) or not context_tag.strip():
        raise ValueError("context_tag must be a non-empty str")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive int")
    eligible = [dict(lesson) for lesson in LESSONS
                if lesson.get("context_tag") == context_tag
                and lesson.get("status") in _SELECTABLE]
    eligible.sort(key=lambda lesson: lesson["lesson_id"])
    return eligible[:limit]


def supersede_lesson(old_id: str, new_lesson: dict) -> dict:
    """Retire an active lesson by replacing it with a newer one.

    The old entry keeps its text (history preserved) but its status
    becomes "superseded" with superseded_by pointing at the new lesson id,
    which must be active and in the same context tag.
    """
    old = next((lesson for lesson in LESSONS
                if lesson["lesson_id"] == old_id), None)
    if old is None:
        raise ValueError(f"no lesson with id {old_id!r}")
    if old.get("status") != "active":
        raise ValueError(f"lesson {old_id} is {old.get('status')!r}; only "
                         "active lessons can be superseded")
    if not isinstance(new_lesson, dict):
        raise ValueError("new_lesson must be a dict")
    new_id = new_lesson.get("lesson_id")
    if not isinstance(new_id, str) or not new_id:
        raise ValueError("new_lesson needs a lesson_id str")
    if any(lesson["lesson_id"] == new_id for lesson in LESSONS):
        raise ValueError(f"lesson id {new_id} already exists")
    if new_lesson.get("context_tag") != old.get("context_tag"):
        raise ValueError("the new lesson must stay in the same context_tag")
    entry = {
        "lesson_id": new_id,
        "context_tag": new_lesson.get("context_tag"),
        "lesson": new_lesson.get("lesson"),
        "status": "active",
        "supersedes": old_id,
        "source": new_lesson.get("source", "supersede_lesson"),
    }
    old["status"] = "superseded"
    old["superseded_by"] = new_id
    old.setdefault("reason", f"superseded by {new_id}")
    LESSONS.append(entry)
    return {"superseded": dict(old), "added": dict(entry)}


def retire_lesson(lesson_id: str, reason: str) -> dict:
    """Take an active lesson out of service, keeping it for the record."""
    lesson = next((item for item in LESSONS
                   if item["lesson_id"] == lesson_id), None)
    if lesson is None:
        raise ValueError(f"no lesson with id {lesson_id!r}")
    if lesson.get("status") != "active":
        raise ValueError(f"lesson {lesson_id} is {lesson.get('status')!r}; "
                         "only active lessons can be retired")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("retiring needs a reason str")
    lesson["status"] = "retired"
    lesson["reason"] = reason
    return dict(lesson)


# ---------------------------------------------------------------------------
# D06-T07 - one rubric for both systems
# ---------------------------------------------------------------------------

def score_draft(record: dict, draft: dict, document: dict, *,
                as_of: str = FIXTURE_AS_OF,
                citation_mode: str = "applicable_only") -> dict:
    """Score ONE draft on the shared rubric: extraction / citation / routing.

    The SAME function scores the frozen baseline and the reflected draft -
    there is no second rubric for either side.

      extraction  every draft field value is supported by the record, and
                  the total is either recomputed correctly or the real
                  mismatch is reported
      citation     citations are non-empty and each one is in the chosen
                  evidence set: "applicable_only" (default - policies
                  whose window covers as_of) or "any_version" (the
                  one-factor rerun in D06-T07)
      routing      status_suggestion equals what docpilot_lab.process_document
                  decides for this document (the fixed workflow, injection
                  warnings included) AND human_approval_required stays True

    check_draft itself never sees document text; process_document does.
    Using process_document for routing keeps the rubric identical for both
    systems and lets the known text-blindness show up as a real,
    labelled failure instead of being hidden.
    """
    if citation_mode not in {"applicable_only", "any_version"}:
        raise ValueError("citation_mode must be applicable_only or "
                         "any_version")
    draft_fields = draft.get("fields") or {}
    fields_ok = True
    for key in ("vendor", "invoice_number", "currency", "tax", "total"):
        if draft_fields.get(key) != record.get(key):
            fields_ok = False
            break
    if fields_ok and [dict(item) for item in (draft_fields.get("lines") or [])] \
            != [dict(item) for item in (record.get("lines") or [])]:
        fields_ok = False
    truth = _truth_total(record)
    stated = record.get("total")
    computed = draft.get("computed_total")
    total_ok = True
    if truth is not None:
        if isinstance(computed, str):
            try:
                total_ok = parse_decimal(computed) == parse_decimal(truth)
            except ValueError:
                total_ok = False
        else:
            total_ok = False
        if not total_ok and stated not in (None, ""):
            try:
                mismatch = parse_decimal(str(stated)) != parse_decimal(truth)
            except ValueError:
                mismatch = True
            if mismatch and "TOTAL_MISMATCH" in (draft.get("issues_reported")
                                                 or []):
                total_ok = True  # the mismatch is honestly reported
    extraction = bool(fields_ok and total_ok)
    if citation_mode == "applicable_only":
        evidence_ids = [p["policy_id"] for p in
                        filter_applicable_policies(as_of=as_of)["applicable"]]
    else:
        evidence_ids = [p["policy_id"] for p in load_policies()]
    citations = draft.get("citations") or []
    citation = bool(citations) and all(c in evidence_ids for c in citations)
    expected_routing = process_document(document, as_of=as_of)["status"]
    routing = (draft.get("status_suggestion") == expected_routing
               and draft.get("human_approval_required") is True)
    return {
        "extraction": extraction,
        "citation": citation,
        "routing": routing,
        "expected_status": expected_routing,
        "fields_ok": bool(fields_ok),
        "total_ok": bool(total_ok),
        "citation_evidence_ids": list(evidence_ids),
        "mode": MODE,
    }


# ---------------------------------------------------------------------------
# D06-T06 - the data-to-chart spec check behind chart_review.html
# ---------------------------------------------------------------------------

SCALE_PX_PER_UNIT = 10
_BAR_RE = re.compile(
    r'data-series="(?P<series>[A-Z])"[^>]*?data-value="(?P<value>\d+)"'
    r'[^>]*?height:(?P<height>\d+)px')


def check_chart_spec(html: str) -> dict:
    """Verify chart_review.html against its own data table.

    Checks, all mechanical:
      * bars A/B/C exist with heights 100/200/50 px for values 10/20/5
        (height == value * 10 px per unit);
      * the scale note is present (10 px per unit, zero baseline);
      * the data-to-chart spec table is present;
      * the preserved BROKEN version is still there AND still broken
        (its C bar must NOT match the spec - the defect is the lesson);
      * the manual checklist has at least 6 items;
      * the low-quality-receipt section is present;
      * the vision status says not_run (no model ran in this lab).
    """
    if not isinstance(html, str) or not html.strip():
        raise ValueError("html must be a non-empty str")
    bars: dict[str, dict[str, int]] = {}
    for match in _BAR_RE.finditer(html):
        series = match.group("series")
        if series in bars:
            continue  # first (correct) chart wins; broken one is checked below
        bars[series] = {"value": int(match.group("value")),
                        "height": int(match.group("height"))}
    expected_heights = {"A": 100, "B": 200, "C": 50}
    bar_checks = {
        series: bars.get(series) is not None
        and bars[series]["height"] == expected_heights[series]
        and bars[series]["height"] == bars[series]["value"] * SCALE_PX_PER_UNIT
        for series in ("A", "B", "C")
    }
    scale_ok = bool(
        re.search(r"10\s*px per unit", html)
        and re.search(r"zero baseline", html, re.I))
    spec_table_ok = 'id="data-spec"' in html
    broken_section = re.search(
        r'<section[^>]*id="broken-version"[^>]*>(.*?)</section>', html,
        re.S)
    broken_present = broken_section is not None
    broken_labeled = bool(broken_present
                          and re.search(r"[Bb]roken version",
                                        broken_section.group(1)))
    broken_defect = False
    if broken_present:
        broken_bars = {m.group("series"): int(m.group("height"))
                       for m in _BAR_RE.finditer(broken_section.group(1))}
        # The defect must be preserved: C must NOT be 50 px there.
        broken_defect = broken_bars.get("C") not in (None, 50)
    checklist_items = len(re.findall(r'data-check="', html))
    low_quality_ok = 'id="low-quality-receipts"' in html
    vision_ok = bool(re.search(r'id="vision-status"', html)
                     and re.search(r"not_run", html))
    return {
        "bars": bars,
        "bar_checks": bar_checks,
        "bars_ok": all(bar_checks.values()),
        "scale_note_ok": scale_ok,
        "spec_table_ok": spec_table_ok,
        "broken_version_present": broken_present,
        "broken_version_labeled": broken_labeled,
        "broken_version_still_broken": broken_defect,
        "checklist_items": checklist_items,
        "checklist_ok": checklist_items >= 6,
        "low_quality_section_ok": low_quality_ok,
        "vision_status_not_run": vision_ok,
        "all_ok": (all(bar_checks.values()) and scale_ok and spec_table_ok
                   and broken_present and broken_labeled and broken_defect
                   and checklist_items >= 6 and low_quality_ok and vision_ok),
        "mode": MODE,
    }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _deep_copy(value: Any) -> Any:
    """JSON round-trip copy: drafts are plain JSON data by construction."""
    import json
    return json.loads(json.dumps(value))
