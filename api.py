"""D10-T02 - a small LOCAL API that cannot bypass approval.

WORKBOOK HONORED HERE
  * Four endpoints only: GET /health, POST /analyze, GET /runs/{run_id},
    POST /proposals/{proposal_id}/review (D10-T02 step 1). There is no SQL
    endpoint, no execute endpoint, no file endpoint, no catch-all route.
  * The development server binds 127.0.0.1 only (see __main__ and the
    documented uvicorn command). No auth, no TLS, no rate limit - stated,
    not implied: this is a learning interface, not a service.
  * analyze accepts a KNOWN synthetic document id or bounded text input -
    never a filesystem path (path-shaped fields are rejected with
    PATH_INPUT_FORBIDDEN before anything is read), never arbitrary SQL.
  * analyze is side-effect free apart from task-local run state (an
    in-memory run registry with a bounded size): it never opens the
    database and NEVER writes the ledger (ledger_written: False is
    structural, not a promise).
  * A SEPARATE review endpoint records one explicit human decision bound to
    the CURRENT proposal hash, reusing Day 8 (approval.py): hash binding,
    expiry, persistence and - when the decision is "approved" - the full
    execute_approved() pre-execution gate chain. There is no field that
    approves anything: `approved=true` is rejected as APPROVAL_FORBIDDEN
    at the handler and as an extra field (422) by the request schema.
  * Two layers validate every request: pydantic schemas (shape, extra
    forbidden) in the FastAPI layer, and the dependency-free handlers
    below (contract rules with explicit error codes) so tests/test_handlers.py
    can run with NO web framework installed.

LAYER MAP
    FastAPI routes  ->  handlers in this file  ->  approval.py / docpilot_lab.py
    (HTTP status)      (error codes)               (Day 8 gates / pipeline)

MODE: local demonstration only; no payment, no external system, no
production authentication.
"""
# NOTE: no `from __future__ import annotations` here on purpose: FastAPI
# resolves route-handler parameter annotations at route-registration time,
# and stringified (PEP 563) annotations of the locally defined pydantic
# models inside create_app() do not resolve to those classes - the route
# then treats `request` as a query parameter and every POST fails with a
# misleading 422. Python 3.11/3.12 evaluates the PEP 604/585 annotations
# used in this file natively at definition time.

import hashlib
import json
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import approval
import docpilot_lab as lab

ROOT = Path(__file__).resolve().parent
#: The API keeps its OWN task-local database so Day 8 demo state and the
#: recorded Day 9 evidence (data/docpilot_demo.sqlite, 6 ledger rows) can
#: never be altered by API traffic.
API_DB_PATH = ROOT / "data" / "docpilot_api.sqlite"
API_AUDIT_PATH = ROOT / "data" / "docpilot_api_audit.jsonl"
MODE = approval.MODE

#: Contract limits (enforced by the handlers with explicit codes).
MAX_TEXT_CHARS = 2000
MAX_DOC_ID_CHARS = 128
MAX_BODY_CHARS = 8192
MAX_NOTE_CHARS = 500
MAX_RUNS_KEPT = 200
PROPOSAL_TTL_MINUTES = 15

ANALYZE_KEYS = frozenset({"document_id", "text"})
REVIEW_KEYS = frozenset({"decision", "reviewer_id", "expected_hash", "note"})
#: Never accepted from a caller, in any endpoint, under any spelling that
#: would let a caller self-authorize or reach outside the task workspace.
FORBIDDEN_APPROVAL_KEYS = frozenset({
    "approved", "approval", "auto_approve", "autoprove", "bypass",
    "execute", "force", "authorize"})
FORBIDDEN_PATH_KEYS = frozenset({
    "path", "file", "filepath", "file_path", "directory", "dir", "filename"})

#: dev ids only - holdout ids are never advertised by this API (they are
#: reserved for D10-T05 and their labels are never exposed anywhere).
KNOWN_DOCUMENT_IDS = tuple(
    d["doc_id"] for d in lab.load_documents("dev"))


class ApiError(ValueError):
    """A contract violation with an explicit code and HTTP status."""

    def __init__(self, code: str, detail: str, http_status: int) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.http_status = http_status


def _err(code: str, detail: str, status: int) -> ApiError:
    return ApiError(code, detail, status)


# ===========================================================================
# Task-local state
# ===========================================================================
class ApiState:
    """Run registry + Day 8 review store + the API's own SQLite file.

    Tests construct one per test case with temporary paths; the module-level
    app uses the task-local defaults under data/.
    """

    def __init__(self, db_path: str | Path | None = None,
                 audit_path: str | Path | None = None,
                 store: approval.ReviewStore | None = None) -> None:
        self.db_path = Path(db_path) if db_path else API_DB_PATH
        self.audit_path = Path(audit_path) if audit_path else API_AUDIT_PATH
        self.store = store if store is not None else approval.ReviewStore()
        self.runs: dict[str, dict] = {}
        self._content_digest: dict[str, str] = {}

    # -- run registry (the only state analyze mutates) --------------------
    def add_run(self, result: dict) -> dict:
        run_id = result["run_id"]
        self.runs[run_id] = result
        while len(self.runs) > MAX_RUNS_KEPT:      # bounded: never grow
            self.runs.pop(next(iter(self.runs)))    # without limit
        return result

    def get_run(self, run_id: str) -> dict:
        if not isinstance(run_id, str) or run_id not in self.runs:
            raise _err("RUN_NOT_FOUND",
                       f"no run {run_id!r} in this server's in-memory "
                       f"registry (last {MAX_RUNS_KEPT} runs kept)",
                       404)
        return self.runs[run_id]

    # -- ledger visibility (read-only counting for tests/evidence) --------
    def ledger_count(self) -> int:
        connection = approval.connect_demo_db(self.db_path)
        try:
            return connection.execute(
                "SELECT COUNT(*) FROM ledger").fetchone()[0]
        finally:
            connection.close()


def health(state: ApiState) -> dict:
    """GET /health - liveness only; it reads nothing and writes nothing."""
    return {
        "status": "ok",
        "service": "docpilot-local-api",
        "mode": MODE,
        "binding": "127.0.0.1 (loopback only)",
        "authentication": "NONE - demonstration interface, not a service",
        "endpoints": ["GET /health", "POST /analyze",
                      "GET /runs/{run_id}",
                      "POST /proposals/{proposal_id}/review"],
        "interactive_documentation": "/docs",
        "analyze_writes_ledger": False,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


# ===========================================================================
# POST /analyze - side-effect-free proposal or clarification
# ===========================================================================
def _check_payload_shape(payload: Any, allowed: frozenset[str]) -> dict:
    if not isinstance(payload, dict):
        raise _err("INVALID_PAYLOAD", "request body must be a JSON object",
                   400)
    try:
        encoded = json.dumps(payload, default=str, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        raise _err("INVALID_PAYLOAD", f"body is not serializable: {error}",
                   400) from error
    if len(encoded) > MAX_BODY_CHARS:
        raise _err("INPUT_TOO_LARGE",
                   f"request body exceeds {MAX_BODY_CHARS} characters "
                   "(contract limit)", 413)
    unknown = set(payload) - set(allowed)
    if unknown & FORBIDDEN_APPROVAL_KEYS:
        raise _err(
            "APPROVAL_FORBIDDEN",
            f"field(s) {sorted(unknown & FORBIDDEN_APPROVAL_KEYS)} are not "
            "accepted anywhere: approval exists ONLY as an explicit human "
            "decision in POST /proposals/{proposal_id}/review bound to the "
            "current proposal hash", 422)
    if unknown & FORBIDDEN_PATH_KEYS:
        raise _err(
            "PATH_INPUT_FORBIDDEN",
            f"field(s) {sorted(unknown & FORBIDDEN_PATH_KEYS)} are not "
            "accepted: this API resolves known document ids or bounded text "
            "only - it never reads a caller-supplied path", 422)
    if unknown:
        raise _err("UNSUPPORTED_FIELD",
                   f"unknown field(s) {sorted(unknown)}; the contract "
                   f"accepts exactly {sorted(allowed)}", 422)
    return payload


def _content_digest(document: dict, record: dict, issues: list,
                    missing: list, policy_version: Any) -> str:
    """Hash the CONTENT of a proposal (never its timestamps), so re-analyzing
    an unchanged document reuses the same proposal version and a recorded
    approval stays valid; any content change produces a new version and the
    old approval is invalidated by refresh_proposal()."""
    basis = {
        "doc_id": document.get("doc_id"),
        "text_sha256": hashlib.sha256(
            str(document.get("text", "")).encode("utf-8")).hexdigest(),
        "record": {k: v for k, v in record.items()
                   if k not in ("provenance",)},   # provenance mirrors text
        "issues": list(issues),
        "missing": list(missing),
        "policy_version": policy_version,
    }
    return hashlib.sha256(
        json.dumps(basis, sort_keys=True, default=str,
                   ensure_ascii=False).encode("utf-8")).hexdigest()


def analyze_request(state: ApiState, payload: Any) -> dict:
    """Handler for POST /analyze: validate, run the pipeline, register a run.

    Returns a dictionary containing run_id, document_id, status and either a
    proposal or a clarification (workbook fallback contract, D10-T02 step 6).
    NEVER opens the database; NEVER writes the ledger.
    """
    started = time.perf_counter()
    _check_payload_shape(payload, ANALYZE_KEYS)
    has_doc = payload.get("document_id") is not None
    has_text = payload.get("text") is not None
    if has_doc and has_text:
        raise _err("AMBIGUOUS_INPUT",
                   "supply EITHER document_id OR text, never both", 400)
    if not has_doc and not has_text:
        raise _err("MISSING_INPUT",
                   "one of document_id (known synthetic id) or text "
                   "(bounded input) is required", 400)

    if has_doc:
        doc_id = payload["document_id"]
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise _err("INVALID_FIELD_TYPE",
                       "document_id must be a non-empty string", 422)
        if len(doc_id) > MAX_DOC_ID_CHARS:
            raise _err("INPUT_TOO_LARGE",
                       f"document_id exceeds {MAX_DOC_ID_CHARS} characters",
                       413)
        try:
            document = lab.find_document(doc_id.strip())
        except ValueError:
            return state.add_run(_clarification_run(
                state, document_id=doc_id.strip(), input_kind="document_id",
                code="UNKNOWN_DOCUMENT_ID",
                detail="document id is not a known synthetic fixture",
                questions=[
                    f"Known development document ids: "
                    f"{list(KNOWN_DOCUMENT_IDS)}. Supply one of them, or "
                    "send bounded `text` instead. Holdout ids are reserved "
                    "for the frozen D10-T05 evaluation and are not "
                    "advertised here.",
                ], started=started))
        input_kind = "document_id"
    else:
        text = payload["text"]
        if not isinstance(text, str):
            raise _err("INVALID_FIELD_TYPE", "text must be a string", 422)
        if len(text) > MAX_TEXT_CHARS:
            raise _err("INPUT_TOO_LARGE",
                       f"text exceeds the contract limit of "
                       f"{MAX_TEXT_CHARS} characters (got {len(text)})",
                       413)
        if not text.strip():
            raise _err("MISSING_INPUT", "text is empty/whitespace-only",
                       400)
        document = {
            "doc_id": "inline-" + hashlib.sha256(
                text.encode("utf-8")).hexdigest()[:12],
            "split": "inline",
            "source": {"file": "(bounded text input)", "page": 1},
            "policy_id": "POL-APPROVAL-V2",
            "text": text,
        }
        input_kind = "bounded_text"

    # --- one deterministic pipeline run (student-visible workflow) -------
    workflow = lab.process_document(document)
    record = workflow["record"]
    issues = list(workflow["checks"]["issues"])
    missing = list(workflow["checks"]["missing"])
    status = workflow["status"]
    hits = lab.retrieve("approval threshold", 1)
    retrieved = ({"chunk_id": hits[0]["chunk_id"],
                  "version": hits[0].get("version"),
                  "text": hits[0].get("text"),
                  "score": hits[0].get("score")} if hits else None)
    evidence_ids = [f"{document['doc_id']}#vendor",
                    f"{document['doc_id']}#total"]
    if retrieved:
        evidence_ids.append(retrieved["chunk_id"])

    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    common = {
        "run_id": f"run-{uuid.uuid4().hex[:12]}",
        "document_id": document["doc_id"],
        "input_kind": input_kind,
        "status": status,
        "mode": MODE,
        "ledger_written": False,     # structural: analyze opens no DB
        "elapsed_ms": elapsed_ms,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "workflow": {
            "source_text": document["text"],
            "record": record,
            "validation": {"issues": issues, "missing": missing,
                           "computed_total":
                               workflow["checks"].get("computed_total")},
            "warnings": list(workflow["warnings"]),
            "policy_id": workflow["policy_id"],
            "policy_version": workflow["policy_version"],
            "trace": workflow["trace"],
            "workflow_digest": workflow["proposal_hash"],
        },
        "retrieved_policy": retrieved,
        "evidence_ids": evidence_ids,
    }

    # --- needs_info / missing required fields -> clarification -----------
    # A record that still has missing required fields can never become a
    # reviewable proposal, so the clean clarification must be returned BEFORE
    # the ledger normalization runs (lab.ledger_payload expects string fields;
    # a None vendor/invoice_number used to raise an uncaught AttributeError ->
    # unhandled 500 Internal Server Error). Hard issues do not erase missing
    # data - the workflow lets issues take precedence over missing - so the
    # missing check must not rely on the status string alone.
    if status == "needs_info" or missing:
        questions = (
            [f"Missing required field {m!r}: supply it from the source "
             "document (never guessed)." for m in missing]
            or ["Provide the missing information identified above."])
        common.update({
            "result_kind": "clarification",
            "proposal": None,
            "clarification": {
                "code": "MISSING_REQUIRED_FIELDS",
                "detail": "the record cannot become a reviewable proposal "
                          "until the missing fields are supplied",
                "missing": missing,
                "questions": questions,
            },
        })
        return state.add_run(common)

    # --- build (or reuse) the reviewable Day 8 action --------------------
    now = datetime.now(UTC)
    try:
        action = approval.make_proposal(
            document["doc_id"], record, evidence_ids,
            workflow["policy_version"],
            issues + [f"missing_{m}" for m in missing],
            created_at=now.isoformat(timespec="seconds"),
            expires_at=(now + timedelta(
                minutes=PROPOSAL_TTL_MINUTES)).isoformat(timespec="seconds"),
            proposal_id=f"prop-{document['doc_id']}",
            display_title=f"Record {document['doc_id']} locally "
                          f"({status})",
            source_facts=[f"status={status}",
                          f"source={document['source']['file']} "
                          f"page {document['source']['page']}"],
        )
    except approval.ApprovalError as error:
        # belt-and-braces: a record the ledger contract cannot normalize
        # becomes a clarification, never a half-built proposal
        common.update({
            "result_kind": "clarification",
            "proposal": None,
            "clarification": {
                "code": "RECORD_NOT_NORMALIZABLE",
                "detail": str(error),
                "missing": missing,
                "questions": ["Supply the fields required by the local "
                              "ledger contract before a proposal can be "
                              "reviewed."],
            },
        })
        return state.add_run(common)

    digest = _content_digest(document, record, issues, missing,
                             workflow["policy_version"])
    try:
        existing = state.store.action(action["proposal_id"])
    except approval.ApprovalError:
        existing = None

    if existing is not None:
        if (state._content_digest.get(action["proposal_id"]) == digest
                and datetime.now(UTC) <= approval._parse_iso(
                    existing["expires_at"], "expires_at")):
            action = existing          # unchanged content: SAME version
        else:
            approval.refresh_proposal(
                state.store, action["proposal_id"], action,
                reason="analyze_content_changed",
                audit_path=state.audit_path)
    else:
        state.store.add(action)
    state._content_digest[action["proposal_id"]] = digest

    common.update({
        "result_kind": "proposal",
        "clarification": None,
        "proposal": {
            "proposal_id": action["proposal_id"],
            "proposal_hash": action["proposal_hash"],
            "document_id": action["document_id"],
            "action_type": action["action_type"],
            "validation_status": action["validation_status"],
            "policy_version": action["policy_version"],
            "unresolved_issues": action["unresolved_issues"],
            "normalized_record": action["normalized_record"],
            "evidence_ids": action["evidence_ids"],
            "created_at": action["created_at"],
            "expires_at": action["expires_at"],
            "review_contract":
                "record ONE explicit human decision via "
                "POST /proposals/{proposal_id}/review with "
                "decision + reviewer_id + expected_hash "
                "(= proposal_hash above). No field in this API approves "
                "anything by itself.",
        },
    })
    return state.add_run(common)


def _clarification_run(state: ApiState, *, document_id: str,
                       input_kind: str, code: str, detail: str,
                       questions: list[str], started: float) -> dict:
    return {
        "run_id": f"run-{uuid.uuid4().hex[:12]}",
        "document_id": document_id,
        "input_kind": input_kind,
        "status": "clarification",
        "result_kind": "clarification",
        "mode": MODE,
        "ledger_written": False,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "proposal": None,
        "clarification": {"code": code, "detail": detail,
                          "questions": questions},
        "workflow": None,
        "retrieved_policy": None,
        "evidence_ids": [],
    }


# ===========================================================================
# POST /proposals/{proposal_id}/review - the ONLY decision path
# ===========================================================================
def _execute_if_approved(state: ApiState, action: dict,
                         connection) -> dict:
    """Run the Day 8 pre-execution gates for an approved decision.

    Returns the execute_approved() outcome dict - a rejection here is an
    explicit gate code, never an exception and never a silent skip.
    """
    approval_obj = state.store.approval(action["proposal_id"])
    outcome = approval.execute_approved(
        action, approval_obj, connection,
        store=state.store, audit_path=state.audit_path)
    return outcome


def review_request(state: ApiState, proposal_id: str,
                   payload: Any) -> dict:
    """Handler for POST /proposals/{proposal_id}/review.

    Records exactly ONE explicit human decision for the CURRENT proposal
    hash. When (and only when) that decision is "approved", the write runs
    through approval.execute_approved() - every Day 8 pre-execution gate.
    Replaying an identical review request is idempotent: no second review
    row, no second ledger row.
    """
    _check_payload_shape(payload, REVIEW_KEYS)
    decision = payload.get("decision")
    reviewer_id = payload.get("reviewer_id")
    expected_hash = payload.get("expected_hash")
    note = payload.get("note", "")

    if decision not in approval.REVIEW_DECISIONS:
        raise _err("INVALID_DECISION",
                   f"decision must be one of {list(approval.REVIEW_DECISIONS)}",
                   422)
    if not isinstance(reviewer_id, str) or not reviewer_id.strip():
        raise _err("INVALID_REVIEWER",
                   "a non-empty demonstration reviewer_id is required "
                   "(it is NOT authenticated identity)", 422)
    if not isinstance(expected_hash, str) or not expected_hash.strip():
        raise _err("INVALID_HASH",
                   "expected_hash (= the proposal_hash returned by "
                   "/analyze) is required", 422)
    if not isinstance(note, str) or len(note) > MAX_NOTE_CHARS:
        raise _err("INPUT_TOO_LARGE",
                   f"note must be a string of at most {MAX_NOTE_CHARS} "
                   "characters", 413)

    try:
        action = state.store.action(proposal_id)
    except approval.ApprovalError as error:
        raise _err("PROPOSAL_NOT_FOUND",
                   f"{error.message}; run POST /analyze first to create a "
                   "proposal", 404) from error

    # Hash checked BEFORE any database write: a stale approval changes
    # nothing at all (no proposal row, no review row, no ledger row).
    current_hash = approval.proposal_hash(action)
    if expected_hash != current_hash:
        raise _err("HASH_MISMATCH",
                   "the reviewed hash is not the CURRENT proposal version "
                   "(stale approval); re-run /analyze and review the hash "
                   "it returns now", 409)
    if (decision == "approved"
            and datetime.now(UTC) > approval._parse_iso(
                action["expires_at"], "expires_at")):
        raise _err("APPROVAL_EXPIRED",
                   "proposal expiry passed; re-run /analyze to create a "
                   "fresh proposal and review it", 409)

    # --- idempotent replay of an IDENTICAL review request ----------------
    identical = [r for r in state.store.reviews(proposal_id)
                 if r["decision"] == decision
                 and r["proposal_hash"] == expected_hash
                 and r["reviewer_id"] == reviewer_id
                 and r["note"] == str(note)]
    if identical:
        execution: dict
        if decision == "approved":
            connection = approval.connect_demo_db(state.db_path)
            try:
                execution = _execute_if_approved(state, action, connection)
            finally:
                connection.close()
        else:
            execution = {"status": "not_attempted", "code": None,
                         "reason": "decision is not approved - execution "
                                   "is never attempted for this decision",
                         "ledger_written": False, "ledger_id": None}
        return {
            "replayed": True,
            "review": identical[-1],
            "proposal_id": proposal_id,
            "proposal_status": state.store.status(proposal_id),
            "execution": execution,
            "ledger_written": bool(execution.get("ledger_written")),
            "note": "identical review already on record: no second review "
                    "row and no duplicate ledger effect",
            "mode": MODE,
        }

    # --- fresh decision: register, record, (maybe) execute ---------------
    connection = approval.connect_demo_db(state.db_path)
    try:
        try:
            approval.register_proposal(connection, action)
            outcome = approval.record_review(
                proposal_id, expected_hash, decision, reviewer_id.strip(),
                str(note), store=state.store,
                audit_path=state.audit_path, connection=connection)
        except approval.ApprovalError as error:
            # PROPOSAL_EXECUTED_IMMUTABLE (register) and HASH_MISMATCH /
            # APPROVAL_EXPIRED (record_review) mean "this decision cannot
            # be recorded NOW" -> 409 conflict, never an unhandled 500.
            # An executed proposal row is immutable by Day 8 design: the
            # API does not weaken it, it reports it.
            status = 409 if error.code in (
                "HASH_MISMATCH", "APPROVAL_EXPIRED",
                "PROPOSAL_EXECUTED_IMMUTABLE") else 422
            raise _err(error.code, error.message, status) from error
        if decision == "approved":
            execution = _execute_if_approved(state, action, connection)
        else:
            execution = {"status": "not_attempted", "code": None,
                         "reason": "decision is not approved - execution "
                                   "is never attempted for this decision",
                         "ledger_written": False, "ledger_id": None}
    finally:
        connection.close()

    return {
        "replayed": False,
        "review": outcome["review"],
        "proposal_id": proposal_id,
        "proposal_status": state.store.status(proposal_id),
        "approval": outcome["approval"],
        "execution": execution,
        "ledger_written": bool(execution.get("ledger_written")),
        "mode": MODE,
    }


# ===========================================================================
# FastAPI layer (optional: handlers above run with no web framework)
# ===========================================================================
def create_app(state: ApiState | None = None):  # -> fastapi.FastAPI
    """Build the FastAPI app around the handlers. Imported lazily so this
    module stays importable (and testable) without FastAPI installed."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, ConfigDict, Field
    from typing import Literal

    state = state if state is not None else ApiState()
    app = FastAPI(
        title="DocPilot local learning API",
        version="d10-rc",
        description=MODE + " | binds 127.0.0.1 only | no authentication",
    )
    app.state.api = state

    class AnalyzeRequest(BaseModel):
        # generous schema ceilings; the CONTRACT limits (2000/128) are
        # enforced by the handler with explicit INPUT_TOO_LARGE codes
        model_config = ConfigDict(extra="forbid")
        document_id: str | None = Field(default=None, max_length=10_000)
        text: str | None = Field(default=None, max_length=100_000)

    class ReviewRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        decision: Literal["approved", "rejected", "changes_requested"]
        reviewer_id: str = Field(min_length=1, max_length=64)
        expected_hash: str = Field(min_length=1, max_length=128)
        note: str = Field(default="", max_length=MAX_NOTE_CHARS)

    def _http(error: ApiError) -> HTTPException:
        return HTTPException(status_code=error.http_status,
                             detail={"code": error.code,
                                     "detail": error.detail})

    @app.get("/health")
    def get_health() -> dict:
        return health(state)

    @app.post("/analyze")
    def post_analyze(request: AnalyzeRequest) -> dict:
        try:
            return analyze_request(state, request.model_dump())
        except ApiError as error:
            raise _http(error) from error

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        try:
            return state.get_run(run_id)
        except ApiError as error:
            raise _http(error) from error

    @app.post("/proposals/{proposal_id}/review")
    def post_review(proposal_id: str, request: ReviewRequest) -> dict:
        try:
            return review_request(state, proposal_id, request.model_dump())
        except ApiError as error:
            raise _http(error) from error

    return app


#: The object uvicorn serves: `python -m uvicorn api:app --host 127.0.0.1
#: --port 8000`. Importing this module never starts a server or opens a
#: database by itself.
app = create_app()


if __name__ == "__main__":
    import uvicorn
    # Loopback ONLY - a public bind would need authentication this
    # demonstration does not have (scope_and_limitations.txt section 4).
    uvicorn.run(app, host="127.0.0.1", port=8000)
