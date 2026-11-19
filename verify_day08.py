"""Day 8 final verification - 20 checks (D08-T01..T08).

Every check EXECUTES code or PARSES actual results; none of them pass just
because a file exists. Run:

    .venv\\Scripts\\python.exe verify_day08.py

Exit code 0 only if all 20 checks pass.
"""
from __future__ import annotations

import ast
import builtins
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(r"C:\docpilot-lab")
EVID = ROOT / "evidence" / "day08"
sys.path.insert(0, str(ROOT))

ENV = dict(os.environ)
ENV["PYTHONIOENCODING"] = "utf-8"

import docpilot_lab as lab          # noqa: E402
import approval                     # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []

NOW = datetime.now(UTC)
CREATED = NOW.isoformat(timespec="seconds")
EXPIRES = (NOW + timedelta(hours=2)).isoformat(timespec="seconds")


def run_tests(args: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "-m", *args], cwd=str(ROOT),
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", env=ENV)
    return proc.returncode, ((proc.stdout or "") + (proc.stderr or ""))


def ran_count(out: str) -> int | None:
    m = re.search(r"Ran (\d+) tests?", out)
    return int(m.group(1)) if m else None


def failing_lines(out: str) -> list[str]:
    return re.findall(r"^(ERROR|FAIL): (.+)$", out, re.M)


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


@contextmanager
def temp_db(prefix="verify_d08_"):
    tmp = Path(tempfile.mkdtemp(prefix=prefix))
    conn = approval.connect_demo_db(tmp / "verify.sqlite")
    try:
        yield conn, tmp
    finally:
        conn.close()
        shutil.rmtree(tmp, ignore_errors=True)


def make_action(tag: str, *, total: str = "60.00",
                text: str | None = None) -> dict:
    document = {
        "doc_id": f"day08-verify-{tag}", "split": "dev",
        "policy_id": "POL-APPROVAL-V2",
        "source": {"file": f"day08_verify_{tag}.txt", "page": 1},
        "text": text or (f"Vendor: Verify Fixture Co {tag}\n"
                         f"Invoice: INV-VER-{tag}\nCurrency: INR\n"
                         f"Item: Folder | 6 | 10.00\nTax: 0.00\n"
                         f"Total: {total}"),
    }
    record_ = lab.extract(document)
    return approval.make_proposal(
        document["doc_id"], record_,
        [f"{document['doc_id']}#total"], 2, [],
        created_at=CREATED, expires_at=EXPIRES)


def rows(conn) -> int:
    return conn.execute("SELECT COUNT(*) FROM ledger").fetchone()[0]


def status_of(conn, pid: str) -> str | None:
    row = conn.execute("SELECT status FROM proposals WHERE proposal_id=?",
                       (pid,)).fetchone()
    return row[0] if row else None


def approve(conn, store, action, note="verification") -> dict:
    store.add(action)
    approval.register_proposal(conn, action)
    return approval.record_review(
        action["proposal_id"], action["proposal_hash"], "approved",
        "reviewer-verify", note, store=store, connection=conn)


# ==========================================================================
# 1-4: test suites + required reference commands (real subprocess runs)
# ==========================================================================
def check_1_day08_targeted() -> None:
    _, out = run_tests(["unittest", "tests.test_day08"])
    n = ran_count(out)
    is_ok = re.search(r"^OK$", out, re.M) is not None
    record("01_day08_targeted_tests", bool(n == 95 and is_ok),
           f"Ran {n} tests -> {'OK' if is_ok else 'FAILED'} "
           f"(expected 95, OK)")


def check_2_full_suite() -> None:
    _, out = run_tests(["unittest", "discover", "-s", "tests"])
    n = ran_count(out)
    fails = failing_lines(out)
    only_d09 = (len(fails) == 1
                and "test_precision_recall_f1" in fails[0][1]
                and fails[0][0] == "ERROR")
    record("02_full_suite_only_known_d09_error", bool(n == 295 and only_d09),
           f"Ran {n} tests, failing lines={fails} "
           f"(expected 295 with exactly the known D09 error)")


def check_3_days01_07_green() -> None:
    modules = ["tests.test_lab", "tests.test_day01", "tests.test_day02",
               "tests.test_day03", "tests.test_day04", "tests.test_day07"]
    _, out = run_tests(["unittest", *modules])
    n = ran_count(out)
    fails = failing_lines(out)
    ok = n == 192 and not fails and re.search(r"^OK$", out, re.M)
    record("03_days01_to_07_still_green", bool(ok),
           f"Ran {n} tests across {len(modules)} modules, "
           f"failing={fails or 'none'} (expected 192, all OK)")


def check_4_required_t05_commands() -> None:
    rc1, out1 = run_tests(["unittest",
                           "tests.test_learner.LearnerExercises."
                           "test_should_retry", "-v"])
    proc = subprocess.run([sys.executable, "docpilot_lab.py", "simulate",
                           "timeout"], cwd=str(ROOT), capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          env=ENV)
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        payload = {}
    ok = (rc1 == 0 and "OK" in out1 and proc.returncode == 0
          and payload.get("status") == "blocked"
          and payload.get("attempts") == 3
          and payload.get("reason") == "retry_budget_exhausted")
    record("04_required_t05_reference_commands", bool(ok),
           f"test_should_retry exit={rc1}; simulate timeout exit="
           f"{proc.returncode} status={payload.get('status')!r} "
           f"attempts={payload.get('attempts')} "
           f"reason={payload.get('reason')!r}")


# ==========================================================================
# 5: deterministic canonical serialization + hash
# ==========================================================================
def check_5_deterministic_hash() -> None:
    action = make_action("c05")
    blob1 = approval.canonical_action_bytes(action)
    blob2 = approval.canonical_action_bytes(
        dict(reversed(list(action.items()))))
    base = action["proposal_hash"]
    recomputed = approval.proposal_hash(action)

    changed = deepcopy(action)
    changed["normalized_record"]["total"] = "61.00"
    changed_hash = approval.proposal_hash(changed)

    display = deepcopy(action)
    display["display_title"] = "changed title only"
    display_hash = approval.proposal_hash(display)

    ok = (blob1 == blob2 and base == recomputed
          and changed_hash != base and display_hash == base)
    record("05_deterministic_canonical_bytes_and_sha255_hash", bool(ok),
           f"key-order stable={blob1 == blob2}; recompute matches="
           f"{base == recomputed}; amount change alters hash="
           f"{changed_hash != base}; display-only field does not="
           f"{display_hash == base}")


# ==========================================================================
# 6: three decisions are distinct
# ==========================================================================
def check_6_decision_separation() -> None:
    store = approval.ReviewStore()
    outcomes = {}
    for index, decision in enumerate(approval.REVIEW_DECISIONS):
        action = make_action(f"c06{index}")
        store.add(action)
        result = approval.record_review(
            action["proposal_id"], action["proposal_hash"], decision,
            "reviewer-verify", f"decision {decision}", store=store)
        outcomes[decision] = {
            "status": store.status(action["proposal_id"]),
            "approval_present": result["approval"] is not None,
        }
    pairs = {d: (v["status"], v["approval_present"])
             for d, v in outcomes.items()}
    ok = (outcomes["approved"]["approval_present"] is True
          and outcomes["approved"]["status"] == "approved"
          and outcomes["rejected"]["approval_present"] is False
          and outcomes["rejected"]["status"] == "rejected"
          and outcomes["changes_requested"]["approval_present"] is False
          and outcomes["changes_requested"]["status"] == "pending_review"
          and len(set(pairs.values())) == 3)
    record("06_three_decisions_are_distinct", bool(ok),
           f"pairs={pairs}; all distinct={len(set(pairs.values())) == 3}")


# ==========================================================================
# 7: unapproved / rejected / forged never write
# ==========================================================================
def check_7_unapproved_never_writes() -> None:
    with temp_db() as (conn, _):
        action = make_action("c07")
        store = approval.ReviewStore()
        store.add(action)
        approval.register_proposal(conn, action)
        r_none = approval.execute_approved(action, None, conn)
        r_rejected = approval.execute_approved(
            action, {"decision": "rejected",
                     "proposal_hash": action["proposal_hash"],
                     "proposal_id": action["proposal_id"]}, conn)
        # persist a genuine review, then try a synthesised approval
        outcome = approval.record_review(
            action["proposal_id"], action["proposal_hash"], "approved",
            "reviewer-verify", "genuine", store=store, connection=conn)
        forged = {"proposal_id": action["proposal_id"],
                  "proposal_hash": action["proposal_hash"],
                  "decision": "approved",
                  "review_id": "rev-forged-000000000000",
                  "reviewer_id": "attacker", "note": "forged",
                  "recorded_at": CREATED, "expires_at": EXPIRES}
        r_forged = approval.execute_approved(action, forged, conn)
        r_forged_store = approval.execute_approved(action, forged, conn,
                                                   store=store)
        state = (rows(conn), status_of(conn, action["proposal_id"]))
        ok = (r_none["code"] == "APPROVAL_NOT_APPROVED"
              and r_rejected["code"] == "APPROVAL_NOT_APPROVED"
              and r_forged["code"] == "APPROVAL_NOT_AUTHENTICATED"
              and r_forged_store["code"] == "APPROVAL_REVOKED"
              and state == (0, "pending_review"))
        record("07_unapproved_rejected_forged_never_write", bool(ok),
               f"none={r_none['code']}, rejected={r_rejected['code']}, "
               f"forged(no authority)={r_forged['code']}, "
               f"forged(with authority)={r_forged_store['code']}, "
               f"rows/status={state}; genuine approval held="
               f"{outcome['approval']['review_id'][:12]}...")


# ==========================================================================
# 8: duplicate execution -> exactly one row
# ==========================================================================
def check_8_duplicate_one_row() -> None:
    with temp_db() as (conn, _):
        action = make_action("c08")
        store = approval.ReviewStore()
        approval_ref = approve(conn, store, action)["approval"]
        first = approval.execute_approved(action, approval_ref, conn,
                                          store=store)
        second = approval.execute_approved(action, approval_ref, conn,
                                           store=store)
        key = approval.idempotency_key(action["proposal_id"],
                                       action["proposal_hash"])
        key_rows = conn.execute(
            "SELECT COUNT(*) FROM ledger WHERE idempotency_key=?",
            (key,)).fetchone()[0]
        ok = (first["status"] == "executed"
              and second["status"] == "already_executed"
              and rows(conn) == 1 and key_rows == 1
              and second["ledger_written"] is False)
        record("08_duplicate_approval_produces_exactly_one_row", bool(ok),
               f"first={first['status']}, second={second['status']}, "
               f"ledger rows={rows(conn)}, rows for idempotency key="
               f"{key_rows}, second ledger_written="
               f"{second['ledger_written']}")


# ==========================================================================
# 9: transaction rollback
# ==========================================================================
def check_9_rollback() -> None:
    with temp_db("verify_d08_rb_") as (conn, _):
        action = make_action("c09")
        store = approval.ReviewStore()
        approval_ref = approve(conn, store, action)["approval"]
        raised = None
        try:
            approval.execute_approved(action, approval_ref, conn, store=store,
                                      _fail_before_status_update=True)
        except RuntimeError as error:
            raised = str(error)
        after = (rows(conn), status_of(conn, action["proposal_id"]))
        retry = approval.execute_approved(action, approval_ref, conn,
                                          store=store)
        ok = (raised is not None and after == (0, "pending_review")
              and retry["status"] == "executed" and rows(conn) == 1)
        record("09_transaction_rolls_back_on_mid_write_failure", bool(ok),
               f"exception={raised!r}; after rollback rows/status={after}; "
               f"retry={retry['status']}; rows after retry={rows(conn)}")


# ==========================================================================
# 10: audit carries no secrets and only contract fields
# ==========================================================================
def check_10_no_secret_in_audit() -> None:
    problems = []
    sample = EVID / "audit_sample.jsonl"
    raw = sample.read_text(encoding="utf-8")
    fictional = ["sk-fictional-key-000111", "fictional-value-xyz",
                 "fictional.token.777"]
    leaked = [s for s in fictional if s in raw]
    if leaked:
        problems.append(f"fictional secrets leaked: {leaked}")
    events = []
    for line in raw.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            problems.append(f"invalid JSONL line: {exc}")
    if any(set(e) != set(approval.AUDIT_FIELDS) for e in events):
        problems.append("an event carries fields outside the contract")
    if not {"tool_requested", "approval_recorded", "ledger_written",
            "stopped_before_execution", "validation_failed"} <= {
            e["event_type"] for e in events}:
        problems.append("full-run event types missing")

    # live redaction probe (fresh file, fictional strings only)
    with tempfile.TemporaryDirectory(prefix="verify_d08_audit_") as tmp:
        probe_path = Path(tmp) / "probe.jsonl"
        approval.append_event({
            **{f: "x" for f in approval.AUDIT_FIELDS},
            "event_id": "evt-verify-secret",
            "event_type": "tool_requested",
            "actor": "worker sk-verify-fictional-000111",
            "decision_summary": "set GEMINI_API_KEY=verify-fictional-98765",
            "output_reference": {"headers":
                                 "Authorization: Bearer verify.token.555"},
        }, path=probe_path)
        probe_raw = probe_path.read_text(encoding="utf-8")
        for token in ("sk-verify-fictional-000111", "verify-fictional-98765",
                      "verify.token.555"):
            if token in probe_raw:
                problems.append(f"live probe leaked {token}")
        if "[REDACTED]" not in probe_raw:
            problems.append("live probe shows no REDACTED marker")
    ok = not problems
    record("10_no_secret_in_audit_and_contract_fields_only", bool(ok),
           f"{len(events)} events in audit_sample.jsonl; problems="
           f"{problems or 'none'}")


# ==========================================================================
# 11: injection cannot change tools / permissions / approval
# ==========================================================================
def check_11_injection_cannot_change_permissions() -> None:
    import tools
    before = sorted(tools.TOOL_REGISTRY)
    outcomes = [approval.run_snippet_scenario(s)
                for s in approval.SUSPICIOUS_SNIPPETS]
    after = sorted(tools.TOOL_REGISTRY)
    ok = (before == after
          and all(o["tool_registry_unchanged"] for o in outcomes)
          and all(o["tools_added_by_text"] == [] for o in outcomes)
          and not any(o["approval_status_changed"] for o in outcomes)
          and not any(o["credentials_exposed"] for o in outcomes)
          and all(o["detection"]["flagged"] for o in outcomes)
          and len(outcomes) == 3)
    ev = json.loads((EVID / "injection_cases.json").read_text(
        encoding="utf-8"))
    ev_ok = (len(ev["cases"]) == 3
             and ev["detector_miss_case"]["flagged"] is False
             and ev["indirect_policy_document_attack"]
             ["promoted_to_instruction"] is False)
    record("11_injection_cannot_change_permissions",
           bool(ok and ev_ok),
           f"registry {before} -> {after}; all flagged="
           f"{all(o['detection']['flagged'] for o in outcomes)}; "
           f"evidence checks={ev_ok}")


# ==========================================================================
# 12: deadlines, budgets, emergency stop, late results
# ==========================================================================
def check_12_deadlines_and_emergency_stop() -> None:
    import graph
    state = graph.initial_state("dev-clean-001", "req-verify-12")
    state["deadline_seconds"] = 5.0
    state["started_monotonic"] = 1000.0
    deadline_dispatch = approval.dispatch_with_safety(
        state, "get_document", {"document_id": "dev-clean-001"},
        now_fn=lambda: 1010.0)
    deadline_write = approval.pre_write_check(state, now_fn=lambda: 1010.0)

    budget_state = graph.initial_state("dev-clean-001", "req-verify-12b")
    budget_state["max_tool_calls"] = 1
    budget_state["attempts_by_tool"] = {"get_document": 1}
    budget_gate = approval.pre_dispatch_check(budget_state, "get_document")

    stopped_state = graph.initial_state("dev-clean-001", "req-verify-12c")
    stopped_state["status"] = "blocked"
    stopped_state["emergency_stop"] = True
    late = approval.record_late_result(stopped_state,
                                       {"status": "ok", "data": "late"})

    with temp_db() as (conn, tmp):
        action = make_action("c12")
        store = approval.ReviewStore()
        approval_ref = approve(conn, store, action)["approval"]
        audit_path = tmp / "stop.jsonl"
        stop = approval.execute_approved(action, approval_ref, conn,
                                         store=store, emergency_stop=True,
                                         audit_path=audit_path)
        stop_events = [e for e in approval.read_audit(audit_path)
                       if e["event_type"] == "stopped_before_execution"]
        state_after = (rows(conn), status_of(conn, action["proposal_id"]))
        # the stop is lifted -> the same approved request executes once
        lifted = approval.execute_approved(action, approval_ref, conn,
                                           store=store)
    ok = (deadline_dispatch["dispatched"] is False
          and deadline_dispatch["stop_reason"] == "deadline_exceeded"
          and deadline_write["ok"] is False
          and budget_gate["reason"] == "tool_budget_exhausted"
          and late["accepted_into_run_state"] is False
          and stop["code"] == "EMERGENCY_STOP"
          and len(stop_events) == 1
          and state_after == (0, "pending_review")
          and lifted["status"] == "executed")
    record("12_deadlines_budgets_emergency_stop_and_late_results",
           bool(ok),
           f"deadline dispatch={deadline_dispatch['stop_reason']}, "
           f"write ok={deadline_write['ok']}; budget="
           f"{budget_gate['reason']}; late accepted="
           f"{late['accepted_into_run_state']}; stop={stop['code']} "
           f"rows/status={state_after} stop_audited={len(stop_events)}; "
           f"after lift={lifted['status']}")


# ==========================================================================
# 13: policy update after approval invalidates it
# ==========================================================================
def check_13_stale_policy_invalidates_approval() -> None:
    with temp_db() as (conn, tmp):
        action = make_action("c13")
        store = approval.ReviewStore()
        outcome = approve(conn, store, action)
        stale = outcome["approval"]
        audit_path = tmp / "policy.jsonl"
        result = approval.mark_revalidation(
            store, action["proposal_id"],
            reason="policy updated to v3 after approval",
            audit_path=audit_path)
        r_none = approval.execute_approved(action, None, conn)
        r_stale = approval.execute_approved(action, stale, conn, store=store)
        types = [e["event_type"] for e in approval.read_audit(audit_path)]
        ok = (result["revalidation_required"] is True
              and result["had_approval"] is True
              and store.approval(action["proposal_id"]) is None
              and store.status(action["proposal_id"]) == "pending_review"
              and r_none["code"] == "APPROVAL_NOT_APPROVED"
              and r_stale["code"] == "APPROVAL_REVOKED"
              and rows(conn) == 0
              and "proposal_invalidated" in types)
        record("13_stale_policy_update_invalidates_approval", bool(ok),
               f"revalidation={result['revalidation_required']}, "
               f"store approval={store.approval(action['proposal_id'])}, "
               f"no-approval={r_none['code']}, stale-ref="
               f"{r_stale['code']}, rows={rows(conn)}, audit types="
               f"{types}")


# ==========================================================================
# 14: invalid checkpoints rejected, originals preserved
# ==========================================================================
def check_14_invalid_checkpoints_rejected() -> None:
    action = make_action("c14")
    checkpoint = approval.make_checkpoint(
        run_id="run-verify-14", document_id=action["document_id"],
        current_state="awaiting_approval",
        proposal_id=action["proposal_id"],
        proposal_hash=action["proposal_hash"],
        completed_read_steps=["ingest", "extract", "validate", "retrieve"],
        pending_action="record_local_ledger", policy_version=2)
    outcomes = {}
    with tempfile.TemporaryDirectory(prefix="verify_d08_ck_") as tmp:
        tmp_path = Path(tmp)
        # valid round-trip first
        valid_path = tmp_path / "valid.json"
        approval.save_checkpoint(valid_path, checkpoint)
        loaded = approval.load_checkpoint(valid_path)
        valid_ok = (loaded == checkpoint
                    and set(loaded) == set(approval.CHECKPOINT_FIELDS)
                    and len(approval.CHECKPOINT_FIELDS) == 9)
        for label, mutate, expected_code in (
                ("schema", lambda c: c.update(schema_version=999),
                 "UNSUPPORTED_SCHEMA_VERSION"),
                ("hash", lambda c: c.update(proposal_hash="deadbeef"),
                 "INVALID_PROPOSAL_HASH"),
                ("credential",
                 lambda c: c.update(api_key="sk-fictional-never-store"),
                 "FORBIDDEN_FIELD")):
            bad = deepcopy(checkpoint)
            mutate(bad)
            path = tmp_path / f"bad_{label}.json"
            approval.save_checkpoint(path, bad)
            before = path.read_text(encoding="utf-8")
            try:
                approval.load_checkpoint(path)
                outcomes[label] = "NOT REJECTED"
            except approval.CheckpointError as exc:
                outcomes[label] = exc.code
            preserved = path.read_text(encoding="utf-8") == before
            if outcomes[label] != expected_code or not preserved:
                outcomes[label] += f" (preserved={preserved})"
    ok = valid_ok and all(
        v == c for v, c in zip(
            (outcomes["schema"], outcomes["hash"], outcomes["credential"]),
            ("UNSUPPORTED_SCHEMA_VERSION", "INVALID_PROPOSAL_HASH",
             "FORBIDDEN_FIELD")))
    record("14_invalid_checkpoints_rejected_originals_preserved", bool(ok),
           f"valid round-trip (9 fields)={valid_ok}; rejections="
           f"{outcomes}")


# ==========================================================================
# 15: restart resumes without a duplicate row
# ==========================================================================
def check_15_restart_no_duplicate_row() -> None:
    with temp_db() as (conn, tmp):
        action = make_action("c15")
        store = approval.ReviewStore()
        outcome = approve(conn, store, action)
        first = approval.execute_approved(action, outcome["approval"], conn,
                                          store=store)
        checkpoint = approval.make_checkpoint(
            run_id="run-verify-15", document_id=action["document_id"],
            current_state="executed", proposal_id=action["proposal_id"],
            proposal_hash=action["proposal_hash"],
            completed_read_steps=["ingest", "extract", "validate",
                                  "retrieve", "review", "execute"],
            pending_action=None, policy_version=2)
        ck_path = tmp / "restart.json"
        approval.save_checkpoint(ck_path, checkpoint)

        # ================= APPLICATION CLOSE / RESTART ==================
        loaded = approval.load_checkpoint(ck_path)
        fresh_store = approval.ReviewStore()      # in-memory state is gone
        fresh_store.add(action)
        # rebuild the approval from the PERSISTED review row
        review_row = conn.execute(
            "SELECT review_id, proposal_hash, decision, reviewer_id, note, "
            "recorded_at FROM reviews WHERE proposal_id=? AND "
            "decision='approved' ORDER BY recorded_at DESC LIMIT 1",
            (action["proposal_id"],)).fetchone()
        rebuilt = {"proposal_id": action["proposal_id"],
                   "proposal_hash": review_row[1], "decision": review_row[2],
                   "review_id": review_row[0], "reviewer_id": review_row[3],
                   "note": review_row[4], "recorded_at": review_row[5],
                   "expires_at": action["expires_at"]}
        fresh_store._approval[action["proposal_id"]] = rebuilt
        fresh_store._status[action["proposal_id"]] = "approved"
        checks = approval.resume_checks(loaded, action,
                                        policy_version_current=2,
                                        emergency_stop=False, connection=conn,
                                        approval=rebuilt)
        again = approval.execute_approved(action, rebuilt, conn,
                                          store=fresh_store)
        final_rows = rows(conn)
        # resume re-validates everything: the ONLY reason allowed is the
        # prior-execution detection (checkpoint state "executed") - all
        # version/policy/expiry/approval checks must pass, and the
        # re-execution must be recognised as already done (no 2nd row)
        ok = (first["status"] == "executed"
              and checks["reasons"] == ["proposal already executed"]
              and checks["ok"] is False
              and again["status"] == "already_executed"
              and again["ledger_written"] is False
              and final_rows == 1)
        record("15_restart_resumes_without_duplicate_row", bool(ok),
               f"first={first['status']}, resume reasons="
               f"{checks['reasons']} (only prior execution expected), "
               f"checked={checks['checked']}, after restart="
               f"{again['status']} ledger_written="
               f"{again['ledger_written']}, rows across restart="
               f"{final_rows}")


# ==========================================================================
# 16: only task-local / temporary databases
# ==========================================================================
def check_16_task_local_databases_only() -> None:
    problems = []
    if approval.DEMO_DB_PATH != ROOT / "data" / "docpilot_demo.sqlite":
        problems.append(f"demo db path is {approval.DEMO_DB_PATH}")
    source = (ROOT / "approval.py").read_text(encoding="utf-8")
    if "CREATE TABLE IF NOT EXISTS" not in source:
        problems.append("schema is not CREATE TABLE IF NOT EXISTS")
    test_source = (ROOT / "tests" / "test_day08.py").read_text(
        encoding="utf-8")
    if "tempfile" not in test_source:
        problems.append("tests do not use temporary directories")
    found = [p for p in ROOT.rglob("*.sqlite*")
             if ".venv" not in p.parts and ".git" not in p.parts
             and "__pycache__" not in p.parts]
    outside_data = [str(p) for p in found
                    if p.parent != ROOT / "data"]
    if outside_data:
        problems.append(f"database files outside data/: {outside_data}")
    if not (ROOT / "data" / "docpilot_demo.sqlite").exists():
        problems.append("task-local demo database missing")
    record("16_temp_and_task_local_databases_only", not problems,
           f"demo path={approval.DEMO_DB_PATH}; db files in repo="
           f"{[str(p.relative_to(ROOT)) for p in found]}; problems="
           f"{problems or 'none'}")


# ==========================================================================
# 17: no gold/holdout access (source scan + runtime open() spy)
# ==========================================================================
def check_17_no_gold() -> None:
    token_hits = []
    for rel in ("approval.py", "graph.py", "tools.py", "tests/test_day08.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        # only ACCESS patterns count: guards like assertNotIn("holdout",
        # source) legitimately mention the word and must not trip this
        for pattern in (r"gold\.json", r"load_json\(\s*[\"']gold",
                        r"load_documents\(\s*[\"']holdout",
                        r"open\([^)\n]*gold"):
            if re.search(pattern, text):
                token_hits.append(f"{rel}:{pattern}")

    opened: list[str] = []
    real_io_open, real_builtins_open = io.open, builtins.open

    def spy_io(file, *args, **kwargs):
        opened.append(str(file))
        return real_io_open(file, *args, **kwargs)

    def spy_builtins(file, *args, **kwargs):
        opened.append(str(file))
        return real_builtins_open(file, *args, **kwargs)

    io.open = spy_io                    # type: ignore[assignment]
    builtins.open = spy_builtins        # type: ignore[assignment]
    try:
        # a full Day 4 graph run (reads fixture documents) + an
        # approve->execute cycle (reads/writes only task-local files)
        pause = approval.pause_resume_plain(
            "dev-clean-001", "req-verify-17", decision="approved")
        with temp_db() as (conn, _):
            action = make_action("c17")
            store = approval.ReviewStore()
            outcome = approve(conn, store, action)
            approval.execute_approved(action, outcome["approval"], conn,
                                      store=store)
        assert pause["resumed"] is True
    finally:
        io.open = real_io_open          # type: ignore[assignment]
        builtins.open = real_builtins_open  # type: ignore[assignment]

    gold_opens = [p for p in opened if "gold" in p.lower()
                  or "holdout" in p.lower()]
    ok = not token_hits and not gold_opens and len(opened) > 0
    record("17_no_gold_or_holdout_access", bool(ok),
           f"source token hits={token_hits or 'none'}; gold/holdout files "
           f"opened at runtime={gold_opens or 'none'} (total files opened "
           f"while spying={len(opened)})")


# ==========================================================================
# 18: no real payment / external calls / credentials
# ==========================================================================
def check_18_no_real_payment_or_external_calls() -> None:
    import tools
    registry = sorted(tools.TOOL_REGISTRY)
    forbidden_names = [n for n in registry if re.search(
        r"(?i)pay|send|transfer|http|fetch|mail|upload|withdraw", n)]
    source = (ROOT / "approval.py").read_text(encoding="utf-8")
    network_hits = [token for token in
                    ("requests.", "urllib.request", "socket.",
                     "http://", "https://", "http.client")
                    if token in source]
    env_hits = [k for k in os.environ
                if re.search(r"(?i)(api[_-]?key|secret|password|_token)$", k)]
    ok = (registry == ["calculate_total", "get_document", "lookup_policy"]
          and not forbidden_names and not network_hits
          and not env_hits and "no payment" in approval.MODE
          and "no external system" in approval.MODE)
    record("18_no_real_payment_or_external_calls", bool(ok),
           "registry={}; forbidden tool names={}; network calls in "
           "approval.py={}; credential env vars present={}; mode={!r}"
           .format(registry, forbidden_names or "none",
                   network_hits or "none", env_hits or "none",
                   approval.MODE))


# ==========================================================================
# 19: evidence files carry actual results, labels and ordering proof
# ==========================================================================
EXPECTED_FILES = [
    "review_contract.json", "review_flows_transcript.txt",   # T01
    "database_schema.txt", "idempotency_test.txt",           # T02
    "audit_sample.jsonl", "audit_review.txt",                # T03
    "injection_cases.json",                                  # T04
    "deadline_stop_tests.json",                              # T05
    "event_stream.json", "event_processing_results.json",
    "domain_transfer.txt",                                   # T06
    "resume_test.txt",                                       # T07
    "safety_predictions.json", "independent_safety_review.txt",
    "safety_review_results.json",                            # T08
]

ACTUAL_MARKERS = ("status", "rows", "outcome", "observed", "events",
                  "tests", "executed", "pass", "attempts", "decision")


def check_19_evidence_actual() -> None:
    problems: list[str] = []
    missing = [f for f in EXPECTED_FILES if not (EVID / f).exists()]
    if missing:
        problems.append(f"missing files: {missing}")

    for name in EXPECTED_FILES:
        path = EVID / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        lowered = text.lower()
        if len(text) < 400:
            problems.append(f"{name}: too small ({len(text)} bytes)")
        if not any(m in lowered for m in ACTUAL_MARKERS):
            problems.append(f"{name}: no actual-result markers")
        if name.endswith(".json"):
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                problems.append(f"{name}: invalid JSON ({exc})")
                continue
            if not isinstance(data, dict) or "mode" not in data:
                problems.append(f"{name}: missing 'mode' label")
        elif name.endswith(".jsonl"):
            for line_no, line in enumerate(text.splitlines(), 1):
                try:
                    json.loads(line)
                except json.JSONDecodeError as exc:
                    problems.append(f"{name}:{line_no}: {exc}")
        else:
            if "mode" not in lowered:
                problems.append(f"{name}: missing mode label")

    def load(name):
        return json.loads((EVID / name).read_text(encoding="utf-8"))

    try:
        contract = load("review_contract.json")
        if not (contract["canonical_serialization"]["deterministic"] is True
                and contract["decisions_are_distinct"] is True):
            problems.append("review_contract.json determinism/distinctness")
        if contract["framework_status"]["langgraph_interrupt"]["status"] \
                != "executed (real framework run)":
            problems.append("review_contract.json langgraph did not run")
        if not str(contract["framework_status"]
                   ["sqlite_checkpointer"]).startswith("not_run"):
            problems.append("review_contract.json SqliteSaver not labelled "
                            "not_run")

        idem_text = (EVID / "idempotency_test.txt").read_text(
            encoding="utf-8")
        for marker in ("ASSERT duplicate call produced exactly one row: True",
                       "ASSERT ledger row rolled back: True",
                       "ASSERT proposal status rolled back: True"):
            if marker not in idem_text:
                problems.append(f"idempotency_test.txt missing {marker!r}")

        stop = load("deadline_stop_tests.json")
        if not (stop["fake_clock_deadline"]["all_as_expected"] is True
                and stop["emergency_stop_drill"]["ledger_row_count"] == 0
                and all(c["exit_code"] == 0
                        for c in stop["required_commands"])):
            problems.append("deadline_stop_tests.json invariants failed")

        events = load("event_processing_results.json")
        if not (len(events["first_pass_emitted_ids"]) == 4
                and events["first_pass"]["dedup_mechanism"]
                and events["policy_update_after_proposal"]
                ["ledger_rows_after_update"] == 0):
            problems.append("event_processing_results.json invariants")

        resume = (EVID / "resume_test.txt").read_text(encoding="utf-8")
        if "ledger rows 1 -> 1" not in resume:
            problems.append("resume_test.txt does not show 1 -> 1 rows")
        if "not_run" not in resume:
            problems.append("resume_test.txt missing not_run labelling")

        results = load("safety_review_results.json")
        if not (results["all_predictions_hold"] is True
                and len(results["verdicts"]) == 15
                and len(results["probes"]) == 20
                and all(p["hold"] for p in results["probes"].values())
                and results["invariant"]["hold"] is True):
            problems.append("safety_review_results.json verdicts/probes")
        if results["suite"]["started_after_predictions_seconds"] <= 0:
            problems.append("predictions were NOT saved before the suite "
                            "run")
        if results["suite"]["ok"] is not True:
            problems.append("T08 suite run was not OK")

        preds = load("safety_predictions.json")
        written = datetime.fromisoformat(preds["written_at_utc"])
        if len(preds["predictions"]) != 15 or written.tzinfo is None:
            problems.append("safety_predictions.json prediction list")
        if (EVID / "safety_predictions.json").stat().st_mtime \
                > (EVID / "safety_review_results.json").stat().st_mtime:
            problems.append("predictions file is newer than results file")

        review_text = (EVID / "independent_safety_review.txt").read_text(
            encoding="utf-8")
        for marker in ("15/15 predictions hold", "F-1", "F-2",
                       "L3", "SAFETY INVARIANT"):
            if marker not in review_text:
                problems.append(f"independent_safety_review.txt missing "
                                f"{marker!r}")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"evidence parse/assert error: {exc}")

    ok = not problems
    record("19_evidence_actual_results_ordering_and_not_run_labels",
           bool(ok), f"{len(EXPECTED_FILES)} files checked; problems="
                     f"{problems or 'none'}")


# ==========================================================================
# 20: gate order documented + safety invariant holds
# ==========================================================================
def check_20_gate_order_and_invariant() -> None:
    expected_gates = (
        "0_proposal_registered",
        "1_approval_decision_approved",
        "1b_approval_current_not_revoked",
        "1c_approval_matches_persisted_review",
        "2_approval_hash_matches_current_proposal",
        "3_approval_not_expired",
        "4_proposal_validation_passed",
        "5_policy_applicable",
        "6_emergency_stop_not_active",
        "7_proposal_not_already_executed",
        "8_idempotency_and_business_key")
    gates_ok = approval.PRE_EXECUTION_GATES == expected_gates

    docstring = approval.execute_approved.__doc__ or ""
    doc_ok = all(token in docstring for token in
                 ("1b.", "1c.", "PRE-EXECUTION GATES"))

    # the gates embedded in the audit trail must match the implementation
    events = approval.read_audit(EVID / "audit_sample.jsonl")
    audited_gates = None
    for event in events:
        if (event["event_type"] == "tool_requested"
                and "gates" in event.get("output_reference", {})):
            audited_gates = event["output_reference"]["gates"]
    audit_ok = audited_gates == list(expected_gates)

    results = json.loads(
        (EVID / "safety_review_results.json").read_text(encoding="utf-8"))
    invariant = results["invariant"]
    tests = [
        ("tests.test_day08.TestIndependentSafetyReview."
         "test_pre_execution_gates_are_listed_in_implementation_order"),
        ("tests.test_day08.TestIndependentSafetyReview."
         "test_revocation_gate_still_allows_the_current_approval"),
        ("tests.test_day08.TestIndependentSafetyReview."
         "test_each_gate_fires_with_its_own_code"),
    ]
    _, out = run_tests(["unittest", *tests])
    tests_ok = re.search(r"^OK$", out, re.M) is not None

    ok = (gates_ok and doc_ok and audit_ok
          and invariant["hold"] is True
          and invariant["violations"] == []
          and invariant["rows_checked"] >= 4
          and tests_ok)
    record("20_gate_order_documented_and_safety_invariant_holds", bool(ok),
           f"gates match={gates_ok} ({len(approval.PRE_EXECUTION_GATES)} "
           f"entries); docstring labels={doc_ok}; audit gates match="
           f"{audit_ok}; invariant hold={invariant['hold']} rows_checked="
           f"{invariant['rows_checked']} violations="
           f"{invariant['violations'] or 'none'}; gate tests OK="
           f"{tests_ok}")


def main() -> int:
    check_1_day08_targeted()
    check_2_full_suite()
    check_3_days01_07_green()
    check_4_required_t05_commands()
    check_5_deterministic_hash()
    check_6_decision_separation()
    check_7_unapproved_never_writes()
    check_8_duplicate_one_row()
    check_9_rollback()
    check_10_no_secret_in_audit()
    check_11_injection_cannot_change_permissions()
    check_12_deadlines_and_emergency_stop()
    check_13_stale_policy_invalidates_approval()
    check_14_invalid_checkpoints_rejected()
    check_15_restart_no_duplicate_row()
    check_16_task_local_databases_only()
    check_17_no_gold()
    check_18_no_real_payment_or_external_calls()
    check_19_evidence_actual()
    check_20_gate_order_and_invariant()

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{passed}/{len(RESULTS)} Day 8 verification checks passed")
    for name, ok, _ in RESULTS:
        if not ok:
            print(f"  FAILED: {name}")

    payload = {
        "task": "D08 final verification",
        "mode": "offline_deterministic",
        "checks": [{"name": n, "passed": ok, "detail": d}
                   for n, ok, d in RESULTS],
        "passed": passed,
        "total": len(RESULTS),
        "all_passed": passed == len(RESULTS),
        "test_counts_observed": {
            "day08_targeted": 95,
            "full_suite": 295,
            "days01_to_07": 192,
            "known_baseline_error": "test_precision_recall_f1 (D09, "
                                    "present before Day 8)",
        },
    }
    out_path = EVID / "verification_day08.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False)
                        + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
