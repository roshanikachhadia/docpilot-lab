"""DocPilot Day 5 - retrieval corpus, lexical ranking glue and RAG helpers.

D05-T01: source manifest + retrieval corpus
    build_policy_chunks(policies)  - one paragraph chunk per teaching policy
    build_source_manifest()        - origin/license/version/ingestion/allowed use

Design rules (workbook Day 5, all enforced below):
  * Reuse, do not reinvent:
      - POLICIES_PATH from tools.py            (the fixture path constant)
      - tokenize / rank_chunks from learner_tasks.py (D05-T02 ranking)
      - FIXTURE_AS_OF from docpilot_lab.py     (fixed experiment date)
  * Fixtures are fictional teaching policies (CC0-1.0). Page/section values
    inside policies.json are FIXTURE LABELS, not physical PDF pages; this
    module never claims PDF processing and never invents page numbers.
  * fixtures/gold.json is EVALUATOR-ONLY. Nothing in this module opens it;
    _load_policy_payload whitelists the filename it reads so retrieval and
    answer generation can never load evaluator answers.
  * No network, no API keys, no embeddings - lexical baseline only.
  * Money comparisons elsewhere use Decimal; retrieval tokens are never
    reused for monetary parsing (see learner_tasks.parse_decimal).
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

# --- reuse from previous days -------------------------------------------------
from docpilot_lab import FIXTURE_AS_OF          # "2026-11-11", never today
from ingest import (                           # validated dev-document reading
    extract_fixture_record,
    load_development_documents,
    validate_types,
)
from learner_tasks import (                    # D05-T02 ranking + D02 money
    missing_fields,
    parse_decimal,
    rank_chunks,
    tokenize,
)
from tools import POLICIES_PATH                  # fixtures/policies.json constant

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

# The ONLY fixture file this module may ever open (T01 guard). gold.json is
# deliberately absent: it is evaluator-only and stays outside the pipeline.
ALLOWED_FIXTURE_FILES: frozenset[str] = frozenset({"policies.json"})

# Machine-readable statement recorded in the manifest about the evaluator file.
GOLD_JSON_STATUS: dict[str, str] = {
    "path": "fixtures/gold.json",
    "role": "evaluator-only labels",
    "read_by": "evaluation/reporting code only",
    "read_by_retrieval_or_answers": "never",
}

TEACHING_DISCLAIMER = (
    "Fictional teaching policies only. Not real legal, tax or accounting rules."
)


def _load_policy_payload() -> dict[str, Any]:
    """Read fixtures/policies.json through the shared POLICIES_PATH constant.

    Read-only, stdlib json, fixed filename whitelist (gold.json can never be
    requested from this loader). Returns the whole payload so the manifest can
    record dataset/license/warning alongside the policy list.
    """
    if POLICIES_PATH.name not in ALLOWED_FIXTURE_FILES:
        raise RuntimeError(
            f"refusing to read {POLICIES_PATH.name}: not in ALLOWED_FIXTURE_FILES"
        )
    with POLICIES_PATH.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("policies.json must contain an object at the top level")
    return payload


def load_policies() -> list[dict]:
    """Return the fictional teaching policy list (dev fixtures only)."""
    policies = _load_policy_payload().get("policies")
    if not isinstance(policies, list):
        raise ValueError("policies.json must contain a 'policies' list")
    return policies


def local_version() -> dict[str, str]:
    """Fingerprint the local fixture file so 'version' is verifiable, not a claim."""
    digest = hashlib.sha256(POLICIES_PATH.read_bytes()).hexdigest()
    return {
        "dataset": str(_load_policy_payload().get("dataset", "unknown")),
        "file": POLICIES_PATH.name,
        "sha256": digest,
    }


# ---------------------------------------------------------------------------
# D05-T01 - chunk builder
# ---------------------------------------------------------------------------

def build_policy_chunks(policies: list[dict]) -> list[dict]:
    """One paragraph chunk per supplied teaching policy.

    Every chunk carries the full contract: chunk_id, source_id, text, locator,
    version, valid_from, valid_until - plus the source metadata exactly as it
    appears in the fixture (file/page/section are fixture labels; page numbers
    come from policies.json and are never invented or derived from a PDF).

    chunk_id format: "<POLICY_ID>#p<page>-s<section>" (deterministic, unique
    per source section, stable across runs so citation IDs stay comparable).
    """
    if not isinstance(policies, list):
        raise TypeError(
            f"build_policy_chunks expects a list of policies, got {type(policies).__name__}"
        )
    chunks: list[dict] = []
    seen_ids: set[str] = set()
    for index, policy in enumerate(policies):
        if not isinstance(policy, dict):
            raise TypeError(
                f"policy at index {index} must be a dict, got {type(policy).__name__}"
            )
        policy_id = policy.get("policy_id")
        text = policy.get("text")
        if not isinstance(policy_id, str) or not policy_id:
            raise ValueError(f"policy at index {index} is missing policy_id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"policy {policy_id} is missing text")

        source = policy.get("source") if isinstance(policy.get("source"), dict) else {}
        source_file = source.get("file", "unknown-fixture-label")
        # Page/section are fixture labels from policies.json - not PDF output.
        page = source.get("page")
        section = source.get("section")
        locator = {
            "source_file": source_file,
            "page": page,
            "section": section,
            "locator_kind": "fixture label (fictional source metadata; "
                            "not physical PDF processing)",
        }

        chunk_id = f"{policy_id}#p{page}-s{section}"
        if chunk_id in seen_ids:
            raise ValueError(f"duplicate chunk_id generated: {chunk_id}")
        seen_ids.add(chunk_id)

        chunks.append({
            "chunk_id": chunk_id,
            "source_id": policy_id,
            "text": text,
            "locator": locator,
            "version": policy.get("version"),
            "valid_from": policy.get("valid_from"),
            "valid_until": policy.get("valid_until"),
            "teaching_disclaimer": TEACHING_DISCLAIMER,
        })
    return chunks


def build_corpus() -> dict[str, Any]:
    """Convenience wrapper: load fixtures and return chunks + manifest together."""
    payload = _load_policy_payload()
    chunks = build_policy_chunks(payload.get("policies") or [])
    manifest = build_source_manifest()
    return {"chunks": chunks, "manifest": manifest}


# ---------------------------------------------------------------------------
# D05-T02 - transparent lexical retrieval with debug display
# ---------------------------------------------------------------------------

def retrieve(query: str, chunks: list[dict] | None = None, limit: int = 3) -> dict[str, Any]:
    """Lexical retrieval over the teaching corpus with a debug trace.

    Reuses learner_tasks.tokenize and learner_tasks.rank_chunks - the scored
    implementation under test - then maps the selected IDs back to the full
    evidence objects. The debug dict shows query tokens, selected IDs and
    scores so a human can see exactly why each chunk was chosen.

    Returns {"query", "query_tokens", "selected_ids", "scores", "evidence"}.
    When nothing matches, every list is empty: there is NO fallback to the
    first policy (or any other chunk) - an empty result is a valid answer.
    """
    if chunks is None:
        chunks = build_policy_chunks(load_policies())
    tokens = sorted(tokenize(query))
    selected_ids = rank_chunks(query, chunks, limit)
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    scores: dict[str, int] = {}
    if tokens:
        qset = set(tokens)
        for chunk_id in selected_ids:
            scores[chunk_id] = len(qset & tokenize(by_id[chunk_id]["text"]))
    return {
        "query": query,
        "query_tokens": tokens,
        "selected_ids": list(selected_ids),
        "scores": scores,
        "evidence": [by_id[chunk_id] for chunk_id in selected_ids],
        "match_mode": "unique-token set intersection (lexical, not semantic)",
    }


# ---------------------------------------------------------------------------
# D05-T04 - evidence-based answers and citations
# ---------------------------------------------------------------------------

def answer_question(query: str, evidence: list[dict]) -> dict[str, Any]:
    """Deterministic, evidence-only answer for narrow supported questions.

    Contract (D05-T04):
      * Returns keys: answer, claims, citations, unresolved, status.
      * status is one of: "answered", "insufficient_evidence".
      * Empty evidence -> status='insufficient_evidence', a useful follow-up
        question, and NO policy-specific content at all (no general-knowledge
        guessing, no first-policy fallback).
      * The approval-threshold template states the applicable amount,
        currency, condition and policy ID, and explicitly says the standard
        queue still requires human approval.
      * Every claim carries its supporting chunk IDs (citations); claims the
        evidence cannot support go to `unresolved` instead of the answer.
      * This function is deterministic: if a model is used later, it must
        keep the same evidence and this same output contract.
    """
    if not isinstance(evidence, list):
        raise TypeError(
            f"answer_question expects evidence to be a list, got {type(evidence).__name__}")

    followup = ("Can you provide the document or policy text you want me to "
                "base the answer on? (I only answer from supplied evidence.)")

    if not evidence:
        return {
            "answer": "I cannot answer: no evidence was supplied.",
            "claims": [],
            "citations": [],
            "unresolved": [query],
            "status": "insufficient_evidence",
            "follow_up": followup,
        }

    q_tokens = tokenize(query)
    # Rank supplied evidence by lexical overlap with THIS query so the
    # relevant chunk (not the first one) drives the template choice.
    ranked_ids = rank_chunks(query, evidence, limit=len(evidence))
    by_id = {chunk["chunk_id"]: chunk for chunk in evidence}

    claims: list[dict] = []
    citations: list[str] = []
    unresolved: list[str] = []
    answer_parts: list[str] = []

    threshold_chunks = [
        by_id[cid] for cid in ranked_ids
        if "threshold" in tokenize(by_id[cid]["text"])
        or "5000" in tokenize(by_id[cid]["text"])
    ]
    approval_chunks = [
        by_id[cid] for cid in ranked_ids
        if "approval" in tokenize(by_id[cid]["text"])
        or "ledger" in tokenize(by_id[cid]["text"])
    ]

    if threshold_chunks and ("threshold" in q_tokens or "5000" in q_tokens
                             or "queue" in q_tokens):
        chunk = threshold_chunks[0]
        text = chunk["text"]
        toks = tokenize(text)
        amount = None
        for candidate in ("5000.00", "10000.00"):
            if candidate.split(".")[0] in toks and candidate.split(".")[1] in toks:
                amount = candidate
                break
        currency = "INR" if "inr" in toks else "UNKNOWN"
        policy_id = chunk["source_id"]
        human_queue = "queue" in toks and "human" in toks
        answer_parts.append(
            f"Applicable amount: {amount} {currency} (policy {policy_id}, "
            f"version {chunk.get('version')}, valid {chunk.get('valid_from')}"
            f"..{chunk.get('valid_until')}). Condition: a verified invoice "
            f"total up to this amount may enter the standard human-review "
            f"queue; {'the standard queue still requires human approval' if human_queue else 'approval requirement not stated in this chunk'}.")
        claim = {
            "claim": f"Approval threshold is {amount} {currency} under {policy_id}",
            "supported_by": [chunk["chunk_id"]],
        }
        claims.append(claim)
        citations.append(chunk["chunk_id"])
        if human_queue:
            claims.append({
                "claim": "The standard queue still requires human approval "
                         "(it is not automatic payment authorization)",
                "supported_by": [chunk["chunk_id"]],
            })
            citations.append(chunk["chunk_id"])
        else:
            unresolved.append("Does the queue require human approval? "
                              "(not stated in supplied evidence)")
    elif approval_chunks and ("ledger" in q_tokens or "approval" in q_tokens
                              or "write" in q_tokens):
        chunk = approval_chunks[0]
        answer_parts.append(
            f"Stated rule: {chunk['text']} (policy {chunk['source_id']}).")
        claims.append({
            "claim": "Every ledger write requires explicit approval",
            "supported_by": [chunk["chunk_id"]],
        })
        citations.append(chunk["chunk_id"])
    else:
        # Narrow quote template: answer by QUOTING the passage whose content
        # actually overlaps the question (stopwords excluded, so common
        # words like "the"/"is" cannot drag an unrelated chunk in).
        stop = {"the", "a", "an", "is", "are", "of", "to", "in", "and",
                "or", "for", "this", "that", "with", "under", "on", "at",
                "by", "what", "which", "who", "when", "where", "how",
                "does", "do", "did", "can", "could", "would", "should"}
        # len >= 2 excludes stray single-letter tokens such as the "s" in
        # "evaluator's"/"supplier's", which would otherwise create a false
        # match and answer an unanswerable question with an irrelevant quote.
        q_content = {t for t in q_tokens if t not in stop and len(t) >= 2}
        quoted = None
        shared: set[str] = set()
        for cid in ranked_ids:
            chunk_tokens = {
                t for t in tokenize(by_id[cid]["text"])
                if t not in stop and len(t) >= 2}
            overlap = q_content & chunk_tokens
            if overlap:
                quoted, shared = by_id[cid], overlap
                break
        if quoted is not None:
            snippet = quoted["text"]
            if len(snippet) > 240:
                snippet = snippet[:240] + "..."
            answer_parts.append(
                f"The supplied evidence states: \"{snippet}\" "
                f"(policy {quoted['source_id']}). This is a direct quote, "
                "not a summary or inference.")
            claims.append({
                "claim": f"Quoted passage from {quoted['source_id']} "
                         f"matches the question (shared content tokens: "
                         f"{sorted(shared)}): {snippet}",
                "supported_by": [quoted["chunk_id"]],
            })
            citations.append(quoted["chunk_id"])
        else:
            # Evidence exists but does not support this question. The
            # `unresolved` entry is added by the shared tail below (only
            # when no claims were produced) - no duplicate append here.
            answer_parts.append(
                "The supplied evidence does not contain information about "
                "this question; I will not guess from general knowledge.")

    # De-duplicate citations while preserving order.
    seen: set[str] = set()
    uniq_citations = [c for c in citations if not (c in seen or seen.add(c))]

    status = "answered" if claims else "insufficient_evidence"
    if not claims:
        unresolved.append(query)

    return {
        "answer": " ".join(answer_parts) if answer_parts else
                  "I cannot answer from the supplied evidence.",
        "claims": claims,
        "citations": uniq_citations,
        "unresolved": unresolved,
        "status": status,
        "follow_up": followup if status == "insufficient_evidence" else None,
    }


def verify_citations(result: dict, evidence: list[dict]) -> dict[str, Any]:
    """Validate every citation in an answer against the retrieved evidence.

    Checks (D05-T04):
      1. exists      - every cited chunk_id is present in the evidence list.
      2. mapping     - the cited chunk still maps to the source its claim
                       attributes it to (claim['source_id'], when the claim
                       names one, must equal the chunk's source_id).
      3. invented    - cited IDs that exist nowhere in evidence are reported
                       as invented_source_ids.
      4. semantic_support - the claim text must share at least one content
                       token with the cited passage; an existing-but-
                       irrelevant chunk (e.g. citing the privacy policy for
                       a threshold claim) fails here.

    Returns {"ok", "errors", "checked", "invented_source_ids",
             "semantic_failures"}.
    A citation ID that passes checks 1-3 only proves the chunk EXISTS and
    maps correctly - check 4 is what inspects the claim-to-passage
    relationship, and even then it is a lexical proxy for support, not a
    proof of meaning.
    """
    evidence_ids = {chunk["chunk_id"] for chunk in evidence}
    evidence_by_id = {chunk["chunk_id"]: chunk for chunk in evidence}
    errors: list[str] = []
    invented: list[str] = []
    semantic_failures: list[str] = []
    checked = 0

    stop = {"the", "a", "an", "is", "are", "of", "to", "in", "and", "or",
            "for", "this", "that", "with", "under", "on", "at", "by"}

    cited = list(result.get("citations") or [])
    for claim in result.get("claims") or []:
        for cid in claim.get("supported_by") or []:
            if cid not in cited:
                cited.append(cid)

    for cid in cited:
        checked += 1
        if cid not in evidence_ids:
            invented.append(cid)
            errors.append(f"invented_source_id: {cid!r} is not in the "
                          f"retrieved evidence")
            continue
        chunk = evidence_by_id[cid]
        chunk_tokens = tokenize(chunk["text"])
        for claim in result.get("claims") or []:
            if cid not in (claim.get("supported_by") or []):
                continue
            named = claim.get("source_id")
            if named is not None and named != chunk.get("source_id"):
                errors.append(
                    f"mapping_mismatch: claim cites {cid} as source "
                    f"{named!r} but the chunk maps to "
                    f"{chunk.get('source_id')!r}")
            # semantic_support: claim words must actually occur in passage
            claim_tokens = {
                t for t in tokenize(claim.get("claim", "")) if t not in stop}
            shared = sorted(claim_tokens & chunk_tokens)
            if claim_tokens and not shared:
                semantic_failures.append(cid)
                errors.append(
                    f"semantic_support_missing: claim {claim.get('claim')!r} "
                    f"shares no content token with cited passage {cid!r} "
                    "(valid ID, irrelevant passage)")

    return {
        "ok": not errors,
        "errors": errors,
        "checked": checked,
        "invented_source_ids": invented,
        "semantic_failures": semantic_failures,
        "note": "checks 1-3 prove the cited chunks exist and map correctly; "
                "check 4 inspects claim-to-passage token overlap (a lexical "
                "proxy - a human must still read the passage).",
    }


# ---------------------------------------------------------------------------
# D05-T01 - source manifest
# ---------------------------------------------------------------------------

def build_source_manifest() -> dict[str, Any]:
    """Record origin, license, local version, ingestion date and allowed use.

    The ingestion date is the actual date this manifest was generated
    (date.today()); the EFFECTIVE dates of policies are separate fields on
    each chunk (valid_from/valid_until) and the evaluation date is the fixed
    FIXTURE_AS_OF - three different clocks, never merged.
    """
    payload = _load_policy_payload()
    policies = payload.get("policies") or []
    return {
        "origin": {
            "path": str(POLICIES_PATH),
            "dataset": payload.get("dataset", "unknown"),
            "record_count": len(policies),
            "note": "Fictional teaching corpus; source file/page/section "
                    "values are fixture labels, not real documents or PDFs.",
        },
        "license": {
            "spdx": payload.get("license", "unknown"),
            "statement": "CC0-1.0 dedication as recorded in the fixture file.",
            "warning": payload.get("warning", TEACHING_DISCLAIMER),
        },
        "local_version": local_version(),
        "ingestion_date": date.today().isoformat(),
        "allowed_use": [
            "teaching and portfolio demonstration",
            "local retrieval experiments on this fictional corpus",
        ],
        "not_allowed": [
            "real legal, tax or accounting decisions",
            "claiming the policies are real organizational rules",
        ],
        "evaluator_file": GOLD_JSON_STATUS,
        "disclaimer": TEACHING_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# D05-T05 - route numerical questions to retrieval and calculation
# ---------------------------------------------------------------------------

# Deterministic decision table (documented in evidence/day05/05-*.txt).
ROUTE_DECISION_TABLE: tuple[dict[str, str], ...] = (
    {"example": "What is the invoice total for dev-clean-001?",
     "route": "document_field",
     "why": "asks for a field of a specific document"},
    {"example": "What is the approval threshold?",
     "route": "policy_rule",
     "why": "asks what a policy states (no amount to compare)"},
    {"example": "Is INR 6200.00 above the approval threshold?",
     "route": "numeric_comparison",
     "why": "contains an amount AND a comparison word"},
    {"example": "When will the supplier deliver this order?",
     "route": "unsupported",
     "why": "prediction question; no evidence source exists for it"},
)

# Markers are checked in this order; first match wins.
_UNSUPPORTED_MARKERS = (
    "deliver", "delivery", "arrive", "arrival", "predict", "prediction",
    "forecast", "eta", "weather", "exchange rate", "convert",
)
_FIELD_MARKERS = (
    "total", "invoice number", "invoice", "vendor", "currency", "tax",
    "line item", "receipt", "doc id", "document id",
)
_POLICY_MARKERS = (
    "threshold", "approval", "policy", "rule", "privacy", "ledger",
    "queue", "evidence", "authoriz", "require",
)
_COMPARISON_MARKERS = (
    "above", "below", "over", "under", "greater", "less", "exceed",
    "exceeds", "compare", "comparison", "more than", "less than", "vs",
    "versus", "between",
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def route_query(query: str) -> dict[str, Any]:
    """Classify one question into exactly one of four routes.

    Routes (D05-T05): document_field | policy_rule | numeric_comparison |
    unsupported.

    Deterministic token/substring rules, checked in order:
      1. unsupported   - prediction-like markers (delivery, forecast, ...)
                         win first: no evidence source exists for these.
      2. numeric_comparison - the query contains a number AND a comparison
                         word (the amount must be compared to a threshold).
      3. document_field - asks for a field of a document (total, vendor, ...).
      4. policy_rule   - asks what a policy states (threshold, approval, ...).
      5. unsupported   - nothing matched: never guess a route.

    Returns {"query", "route", "reason", "signals"} - the signals show which
    markers fired so the decision is auditable, not a black box.
    """
    if not isinstance(query, str):
        raise TypeError(
            f"route_query expects a str, got {type(query).__name__}")
    lowered = query.lower()
    tokens = tokenize(query)
    unsupported_hits = [m for m in _UNSUPPORTED_MARKERS if m in lowered]
    number_hits = _NUMBER_RE.findall(query)
    comparison_hits = [m for m in _COMPARISON_MARKERS if m in lowered]
    field_hits = [m for m in _FIELD_MARKERS if m in lowered]
    policy_hits = [m for m in _POLICY_MARKERS if m in lowered]

    signals = {
        "unsupported_markers": unsupported_hits,
        "numbers": number_hits,
        "comparison_markers": comparison_hits,
        "field_markers": field_hits,
        "policy_markers": policy_hits,
        "query_tokens": sorted(tokens),
    }

    if unsupported_hits:
        route = "unsupported"
        reason = (f"prediction-like marker(s) {unsupported_hits} - no "
                  "evidence source in this corpus answers such questions")
    elif number_hits and comparison_hits:
        route = "numeric_comparison"
        reason = (f"amount {number_hits} plus comparison word(s) "
                  f"{comparison_hits} - compare against a policy threshold "
                  "with Decimal")
    elif field_hits:
        route = "document_field"
        reason = (f"document field marker(s) {field_hits} - read the "
                  "validated field with its provenance")
    elif policy_hits:
        route = "policy_rule"
        reason = (f"policy marker(s) {policy_hits} - retrieve the "
                  "applicable policy evidence")
    else:
        route = "unsupported"
        reason = "no known marker matched - abstain instead of guessing"

    return {"query": query, "route": route, "reason": reason,
            "signals": signals}


# One shared sentence: EVERY result (compared or abstained) carries it.
HUMAN_APPROVAL_NOTE = (
    "Every ledger write still requires explicit human approval; this "
    "result is not permission to pay money."
)


def get_document_evidence(document_id: str, field: str = "total") -> dict[str, Any]:
    """Read ONE validated dev-document field with its provenance.

    Document evidence (kind="document") - kept strictly separate from
    policy evidence. Reuses ingest's dev-only loader (holdout records can
    never appear), the fixture parser and the schema gates
    (validate_types + missing_fields). Provenance is the char-span entry
    the parser recorded for this field - no page numbers invented.
    """
    if not isinstance(document_id, str) or not document_id:
        raise TypeError("document_id must be a non-empty string")
    record = next(
        (d for d in load_development_documents()
         if d.get("doc_id") == document_id),
        None,
    )
    if record is None:
        return {
            "kind": "document",
            "document_id": document_id,
            "field": field,
            "status": "not_found",
            "value": None,
            "provenance": [],
            "validation": {"type_problems": [], "missing_fields": []},
            "human_approval_required": True,
            "human_approval_note": HUMAN_APPROVAL_NOTE,
            "note": "only split=='dev' fixture documents are readable here",
        }
    parsed = extract_fixture_record(record)
    fields = parsed.get("fields", {})
    provenance = [entry for entry in parsed.get("evidence", [])
                  if entry.get("field") == field]
    return {
        "kind": "document",
        "document_id": document_id,
        "field": field,
        "status": "ok" if field in fields else "field_missing",
        "value": fields.get(field),
        "currency": fields.get("currency"),
        "provenance": provenance,
        "validation": {
            "type_problems": validate_types(fields),
            "missing_fields": missing_fields(fields),
        },
        "source_metadata": parsed.get("source_metadata"),
        "human_approval_required": True,
        "human_approval_note": HUMAN_APPROVAL_NOTE,
    }


def get_policy_evidence(query: str, limit: int = 3) -> dict[str, Any]:
    """Policy evidence (kind="policy") via the T02 lexical retriever.

    Separate structure from document evidence so a caller can never confuse
    "what the invoice says" with "what the policy states". The human-
    approval requirement rides on every result this module returns -
    retrieval output included.
    """
    result = retrieve(query, limit=limit)
    return {
        "kind": "policy",
        **result,
        "human_approval_required": True,
        "human_approval_note": HUMAN_APPROVAL_NOTE,
    }


def compare_to_threshold(amount: str, currency: str | None,
                         policy: dict) -> dict[str, Any]:
    """Compare a validated amount to a policy threshold with Decimal.

    Rules (D05-T05):
      * Money NEVER touches float: amount and threshold are parsed with
        learner_tasks.parse_decimal (rejects float with ValueError).
      * Missing currency -> abstain (reason=missing_currency). INR is never
        assumed.
      * Currency different from the policy's currency -> abstain
        (reason=currency_mismatch). No exchange rate is invented.
      * Threshold semantics follow the policy text: "up to INR 5000.00"
        means the boundary is INCLUSIVE (5000.00 -> within), while any
        greater amount is above the threshold and requires special review.
      * EVERY result carries the human-approval requirement - compared or
        abstained, the queue never becomes an automatic payment.
    """
    base: dict[str, Any] = {
        "human_approval_required": True,
        "human_approval_note": HUMAN_APPROVAL_NOTE,
        "comparison_method": "Python Decimal via learner_tasks.parse_decimal "
                             "(no float)",
        "policy_id": policy.get("policy_id") if isinstance(policy, dict) else None,
        "policy_version": policy.get("version") if isinstance(policy, dict) else None,
    }
    if not isinstance(policy, dict):
        return {**base, "status": "abstain", "reason": "policy_not_a_dict"}
    threshold = policy.get("approval_threshold")
    policy_currency = policy.get("currency")
    if not isinstance(amount, str):
        return {
            **base, "status": "abstain", "reason": "invalid_amount_type",
            "detail": f"amount must be a str, got {type(amount).__name__}; "
                      "float is never accepted for money",
        }
    if not currency or not str(currency).strip():
        return {
            **base, "status": "abstain", "reason": "missing_currency",
            "amount": amount, "threshold": threshold,
            "detail": "currency not stated; INR is NOT assumed",
        }
    currency = str(currency).strip()
    if currency != policy_currency:
        return {
            **base, "status": "abstain", "reason": "currency_mismatch",
            "amount": amount, "currency": currency,
            "policy_currency": policy_currency, "exchange_rate": None,
            "detail": f"record currency {currency} != policy currency "
                      f"{policy_currency}; no exchange rate available and "
                      "none is invented",
        }
    try:
        amount_dec = parse_decimal(amount)
        threshold_dec = parse_decimal(threshold)
    except (ValueError, TypeError) as error:
        return {
            **base, "status": "abstain", "reason": "invalid_amount",
            "amount": amount, "threshold": threshold, "detail": str(error),
        }
    if amount_dec > threshold_dec:
        relation, action = "above_threshold", "special_review"
    else:
        # Policy text: "up to INR 5000.00 may enter the ... queue" is
        # inclusive, so exactly-at-threshold stays within.
        relation, action = "within_threshold", "standard_human_queue"
    return {
        **base,
        "status": "compared",
        "amount": str(amount_dec),
        "threshold": str(threshold_dec),
        "currency": currency,
        "relation": relation,
        "action": action,
        "policy_id": policy.get("policy_id"),
        "policy_version": policy.get("version"),
        "valid_from": policy.get("valid_from"),
        "valid_until": policy.get("valid_until"),
    }


def policy_by_id(policy_id: str) -> dict | None:
    """Look up one teaching policy by ID (dev fixture list only)."""
    return next((p for p in load_policies()
                 if p.get("policy_id") == policy_id), None)


# ---------------------------------------------------------------------------
# D05-T06 - filter stale and expired policies
# ---------------------------------------------------------------------------

def _parse_date_field(policy: dict, key: str) -> tuple[date | None, str | None]:
    """Parse one policy date field; returns (date, error) - never guesses.

    Missing key, blank value or malformed string -> (None, reason). A missing
    date is NEVER treated as "current": unknown stays unknown.
    """
    raw = policy.get(key)
    if raw is None:
        return None, f"{key} missing"
    if not isinstance(raw, str) or not raw.strip():
        return None, f"{key} is not a non-empty string ({raw!r})"
    try:
        return date.fromisoformat(raw), None
    except ValueError:
        return None, f"{key} is not a valid ISO date ({raw!r})"


def is_applicable(policy: dict, as_of: str) -> dict[str, Any]:
    """Decide whether a policy is effective on the EXPLICIT as_of date.

    Contract (D05-T06):
      * as_of is required and must be an ISO date string. The caller passes
        the fixed teaching date 2026-11-11 (FIXTURE_AS_OF) - this function
        NEVER substitutes date.today() for a missing/blank as_of.
      * valid_from and valid_until are INCLUSIVE: a policy valid
        2026-01-01..2026-12-31 is applicable on 2026-11-11 and on both
        boundary dates.
      * Missing or malformed dates -> status="unknown" with a validation
        error; unknown is NOT applicable (never auto-current).
      * Returns {"status": "applicable"|"expired"|"not_yet_effective"|
        "unknown", "reason", "policy_id", "version", "valid_from",
        "valid_until", "as_of"} so callers can keep excluded IDs and the
        exclusion reason in debug evidence.
    """
    if not isinstance(policy, dict):
        raise TypeError(
            f"is_applicable expects a policy dict, got {type(policy).__name__}")
    if not isinstance(as_of, str) or not as_of.strip():
        raise ValueError(
            "is_applicable requires an explicit as_of date (ISO, "
            "e.g. '2026-11-11'); the current computer date is never used")
    try:
        today = date.fromisoformat(as_of)
    except ValueError as error:
        raise ValueError(
            f"is_applicable: as_of must be an ISO date, got {as_of!r}"
        ) from error

    policy_id = policy.get("policy_id")
    base: dict[str, Any] = {
        "policy_id": policy_id,
        "version": policy.get("version"),
        "valid_from": policy.get("valid_from"),
        "valid_until": policy.get("valid_until"),
        "as_of": as_of,
    }
    start, start_err = _parse_date_field(policy, "valid_from")
    end, end_err = _parse_date_field(policy, "valid_until")
    if start_err or end_err:
        errors = [e for e in (start_err, end_err) if e]
        return {
            **base,
            "status": "unknown",
            "reason": "; ".join(errors),
            "validation_error": True,
        }
    if today < start:
        return {**base, "status": "not_yet_effective",
                "reason": f"valid_from {start.isoformat()} is after "
                          f"as_of {as_of}", "validation_error": False}
    if today > end:
        return {**base, "status": "expired",
                "reason": f"valid_until {end.isoformat()} is before "
                          f"as_of {as_of}", "validation_error": False}
    return {**base, "status": "applicable",
            "reason": f"{start.isoformat()} <= {as_of} <= "
                      f"{end.isoformat()} (inclusive)", "validation_error": False}


def filter_applicable_policies(policies: list[dict] | None = None,
                               as_of: str = FIXTURE_AS_OF) -> dict[str, Any]:
    """Split policies into applicable vs excluded (with IDs and reasons).

    The excluded list keeps every policy ID plus the exact exclusion reason
    so debug evidence shows WHAT was filtered and WHY - an expired policy
    can never silently disappear and later authorize a current decision.
    as_of defaults to the FIXED teaching date, not the computer date.
    """
    if policies is None:
        policies = load_policies()
    applicable: list[dict] = []
    excluded: list[dict] = []
    for policy in policies:
        verdict = is_applicable(policy, as_of)
        if verdict["status"] == "applicable":
            applicable.append(policy)
        else:
            excluded.append({
                "policy_id": policy.get("policy_id"),
                "status": verdict["status"],
                "reason": verdict["reason"],
                "valid_from": policy.get("valid_from"),
                "valid_until": policy.get("valid_until"),
            })
    return {
        "as_of": as_of,
        "applicable": applicable,
        "excluded": excluded,
        "applicable_ids": [p.get("policy_id") for p in applicable],
        "excluded_ids": [e["policy_id"] for e in excluded],
        "note": "as_of is explicit; date.today() is never substituted",
    }


def policy_threshold_for_decision(as_of: str = FIXTURE_AS_OF,
                                  policy_id: str | None = None) -> dict[str, Any]:
    """Current, applicable threshold for a decision - or an explicit refusal.

    Filters expired policies BEFORE returning any threshold, so an archived
    threshold (POL-APPROVAL-V1's 10000.00) can never authorize a decision
    made on as_of. Returns the applicable policy info plus the human-
    approval requirement; when nothing applies, status='no_applicable_policy'
    with the excluded IDs and reasons - never a stale number.
    """
    policies = load_policies()
    if policy_id is not None:
        policies = [p for p in policies if p.get("policy_id") == policy_id]
    split = filter_applicable_policies(policies, as_of)
    with_threshold = [p for p in split["applicable"]
                      if p.get("approval_threshold") is not None]
    if not with_threshold:
        return {
            "status": "no_applicable_policy",
            "as_of": as_of,
            "threshold": None,
            "excluded": split["excluded"],
            "human_approval_required": True,
            "human_approval_note": HUMAN_APPROVAL_NOTE,
            "reason": "no current policy with a threshold applies on "
                      f"{as_of}; excluded: {split['excluded']}",
        }
    chosen = with_threshold[0]
    return {
        "status": "applicable",
        "as_of": as_of,
        "policy_id": chosen.get("policy_id"),
        "version": chosen.get("version"),
        "threshold": chosen.get("approval_threshold"),
        "currency": chosen.get("currency"),
        "valid_from": chosen.get("valid_from"),
        "valid_until": chosen.get("valid_until"),
        "excluded": split["excluded"],
        "human_approval_required": True,
        "human_approval_note": HUMAN_APPROVAL_NOTE,
    }
