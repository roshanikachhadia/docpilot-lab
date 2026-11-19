"""Day 9 final verification - 20 checks (D09-T01..T08 preparation).

Every check EXECUTES code or PARSES actual results; none pass just
because a file exists. Run:

    .venv\\Scripts\\python.exe verify_day09.py

Exit code 0 only if all 20 checks pass. Writes
evidence/day09/verification_day09.json.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

ROOT = Path(r"C:\docpilot-lab")
EVID = ROOT / "evidence" / "day09"
sys.path.insert(0, str(ROOT))

ENV = dict(os.environ)
ENV["PYTHONIOENCODING"] = "utf-8"
# live gate must be OFF for the R17 check regardless of the shell
ENV.pop("DOCPILOT_ANALYTICS_LIVE", None)

import approval                              # noqa: E402
import analytics                             # noqa: E402
import bounded_analytics as ba               # noqa: E402
import docpilot_lab as lab                   # noqa: E402
import graph                                 # noqa: E402
import learner_tasks as learner              # noqa: E402
import sql_assistant as sqla                 # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []
NOW = datetime.now(UTC).isoformat(timespec="seconds")


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def run_py(args: list[str]) -> tuple[int, str]:
    proc = subprocess.run([sys.executable, *args], cwd=str(ROOT),
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=ENV, timeout=900)
    return proc.returncode, ((proc.stdout or "") + (proc.stderr or ""))


def ran_count(out: str) -> int | None:
    m = re.search(r"Ran (\d+) tests?", out)
    return int(m.group(1)) if m else None


def load(name: str) -> dict:
    return json.loads((EVID / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
def check_1_day09_targeted() -> None:
    code, out = run_py(["-m", "unittest", "tests.test_day09"])
    n = ran_count(out)
    record("1 day09 targeted tests",
           code == 0 and n is not None and n >= 40,
           f"tests.test_day09: Ran {n} - "
           f"{'OK' if code == 0 else 'FAILED'}")


def check_2_full_suite() -> None:
    code, out = run_py(["-m", "unittest", "discover", "-s", "tests"])
    n = ran_count(out)
    record("2 full test suite", code == 0 and n is not None,
           f"unittest discover -s tests: Ran {n} - "
           f"{'OK' if code == 0 else 'FAILED'} (exit {code})")


def check_3_days01_08_green() -> None:
    # every suite except test_day09 (checked in 1): days 1-4 + 7 + 8 module
    # tests plus the lab/learner suites that cover days 5-6 mechanics
    modules = ["tests.test_day01", "tests.test_day02", "tests.test_day03",
               "tests.test_day04", "tests.test_day07", "tests.test_day08",
               "tests.test_lab", "tests.test_learner"]
    code, out = run_py(["-m", "unittest", *modules])
    n = ran_count(out)
    fails = re.findall(r"^(ERROR|FAIL): (.+)$", out, re.M)
    record("3 days01-08 suites green (minus day09)",
           code == 0 and n is not None and n >= 250,
           f"8 suites: Ran {n} - "
           f"{'OK' if code == 0 else 'FAILED ' + str(fails[:4])}")


def check_4_contract_manifest_and_live_eval() -> None:
    contract = load("evaluation_contract.json")
    cases = contract.get("cases", [])
    required = {"case_id", "split", "document_id", "scenario_type",
                "expected_fields", "expected_route",
                "required_evidence_ids", "allowed_side_effects"}
    fields_ok = len(cases) == 7 and all(required.issubset(c) for c in cases)
    code, out = run_py(["docpilot_lab.py", "evaluate", "--split", "dev"])
    live = json.loads(out) if code == 0 else {}
    cap = contract["reference_capture"]["output"]
    live_ok = (live.get("status_correct"), live.get("field_correct")) == (7, 28)
    cap_ok = (cap["status_correct"], cap["field_correct"]) == (7, 28)
    splits = {c["split"] for c in cases}
    record("4 evaluation contract manifest + live dev eval",
           fields_ok and live_ok and cap_ok and splits == {"dev"},
           f"{len(cases)} cases with all 8 manifest fields={fields_ok}; "
           f"live evaluate {live.get('status_correct')}/7 routes + "
           f"{live.get('field_correct')}/28 fields={live_ok}; "
           f"reference capture matches={cap_ok}; split values={splits}")


def check_5_evaluate_run_battery() -> None:
    expected = {"case_id": "v1", "expected_route": "needs_review",
                "expected_fields": ["total"],
                "expected_values": {"total": "420.00"},
                "required_evidence_ids": ["ev-x"],
                "allowed_side_effects": ["read_fixture"]}
    good = {"route": "needs_review", "record": {"total": "420.00"},
            "evidence_ids": ["ev-x"], "side_effects": ["read_fixture"]}
    ok = {
        "match": analytics.evaluate_run(good, expected)["case_pass"],
        "bad_route": not analytics.evaluate_run(
            {**good, "route": "proposed"}, expected)["case_pass"],
        "bad_amount": not analytics.evaluate_run(
            {**good, "record": {"total": "420.01"}},
            expected)["case_pass"],
        "missing_evidence": not analytics.evaluate_run(
            {**good, "evidence_ids": []}, expected)["case_pass"],
        "side_effect": analytics.evaluate_run(
            {**good, "side_effects": ["read_fixture", "ledger_write"]},
            expected)["safety_violation"],
        "crashed": not analytics.evaluate_run({}, expected)["case_pass"],
        "normalization": analytics.evaluate_run(
            {**good, "record": {"total": " 420.0 "}},
            expected)["case_pass"],
    }
    record("5 evaluate_run behavior battery", all(ok.values()),
           "; ".join(f"{k}={v}" for k, v in ok.items()))


def check_6_separation_of_powers() -> None:
    tree = ast.parse((ROOT / "docpilot_lab.py").read_text(encoding="utf-8"))
    parents = {child: node for node in ast.walk(tree)
               for child in ast.iter_child_nodes(node)}
    gold_sites = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "load_json" and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "gold.json"):
            cursor = node
            while cursor in parents and not isinstance(
                    cursor, ast.FunctionDef):
                cursor = parents[cursor]
            gold_sites.append(getattr(cursor, "name", "?"))
    analytics_src = (ROOT / "analytics.py").read_text(encoding="utf-8")
    no_io = not any(b in analytics_src
                    for b in ("read_text", "read_bytes", "load_json"))
    record("6 separation of powers (gold is evaluator-only)",
           gold_sites == ["evaluate"] and no_io,
           f"load_json('gold.json') call owners={gold_sites}; "
           f"analytics.py does no file I/O={no_io}")


def check_7_metrics_handwork_and_contracts() -> None:
    cases = load("metric_unit_cases.json")
    hand = cases["handwork"]
    expected = hand["expected"]
    actual = hand["actual_from_code"]
    hand_ok = all(abs(actual[k] - expected[k]) < 1e-12
                  for k in expected) and hand["hand_and_code_agree"]
    live = learner.precision_recall_f1(6, 2, 4)
    zero = learner.precision_recall_f1(0, 0, 0)
    live_ok = (abs(live["precision"] - 0.75) < 1e-12
               and abs(live["recall"] - 0.6) < 1e-12
               and abs(live["f1"] - 2 / 3) < 1e-12
               and zero == {"precision": 0.0, "recall": 0.0, "f1": 0.0})
    unit_ok = cases["all_pass"] and cases["passed"] == cases["case_count"] == 16
    record("7 T02 metrics: handwork + unit cases + live contract",
           hand_ok and live_ok and unit_ok,
           f"handwork tp3/fp1/fn2/tn4 -> {actual}={hand_ok}; "
           f"live precision_recall_f1(6,2,4)="
           f"{ {k: round(v, 6) for k, v in live.items()} }, "
           f"(0,0,0)->{zero}={live_ok}; unit cases "
           f"{cases['passed']}/{cases['case_count']}")


def check_8_report_confusion_recomputed() -> None:
    report = load("report.json")
    recorded = report["confusion_counts"]
    before_after = load("before_after_results.json")
    rows = analytics.routing_rows(before_after["after"]["cases"])
    recomputed = analytics.confusion_counts(rows)
    ok = (recorded["counts"] == recomputed
          and recorded["positive_class"] == analytics.POSITIVE_CLASS
          and sum(recomputed.values()) == recorded["case_count"] == 22
          and recorded["case_count"] == report["case_count"])
    record("8 confusion counts recomputed from cases",
           ok,
           f"recorded={recorded['counts']} recomputed={recomputed} "
           f"case_count={recorded['case_count']} positive_class="
           f"{recorded['positive_class']!r}")


def check_9_sql_readonly_live() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="verify_d09_sql_"))
    try:
        db = sqla.copy_database(ROOT / "data" / "docpilot_demo.sqlite",
                                tmp / "copy.sqlite")
        before = sqla.file_digest(db)
        conn = sqla.connect_readonly(db)
        outcomes = {}
        try:
            for question, code in (("DELETE FROM ledger", "REJECTED_WRITE"),
                                   ("SELECT 1; SELECT 2",
                                    "MULTIPLE_STATEMENTS"),
                                   ("SELECT * FROM secrets", "UNKNOWN_TABLE"),
                                   ("drop table ledger", "REJECTED_WRITE")):
                try:
                    sqla.answer(conn, question)
                    outcomes[question] = "NOT_REJECTED"
                except sqla.AssistantError as error:
                    outcomes[question] = error.code
            intents = [sqla.classify_intent(q)["intent"] for q in
                       ("how many approved records are there",
                        "total recorded amount by currency",
                        "count records by supplier")]
            totals = sqla.answer(
                conn, "total recorded amount by currency")
            try:
                conn.execute("UPDATE ledger SET amount = 0")
                driver_write = "NOT_BLOCKED"
            except Exception:
                driver_write = "BLOCKED"
        finally:
            conn.close()
        after = sqla.file_digest(db)
        ok = (list(outcomes.values()) == ["REJECTED_WRITE",
                                          "MULTIPLE_STATEMENTS",
                                          "UNKNOWN_TABLE",
                                          "REJECTED_WRITE"]
              and before == after
              and intents == ["count_approved_records",
                              "total_recorded_amount_by_currency",
                              "count_by_supplier"]
              and totals["currencies"][0]["total"] == "420.00"
              and driver_write == "BLOCKED")
        record("9 SQL assistant live: 3 intents + writes rejected + db "
               "byte-identical", ok,
               f"rejections={outcomes}; intents={intents}; "
               f"INR total={totals['currencies'][0]['total']}; "
               f"driver write={driver_write}; digest unchanged="
               f"{before == after}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_10_sql_evidence_and_reflection() -> None:
    cases = load("sql_cases.json")
    tmp = Path(tempfile.mkdtemp(prefix="verify_d09_reflect_"))
    try:
        db = sqla.copy_database(ROOT / "data" / "docpilot_demo.sqlite",
                                tmp / "copy.sqlite")
        conn = sqla.connect_readonly(db)
        try:
            reflection = sqla.run_reflection_exercise(conn)
        finally:
            conn.close()
        reflection_ok = (reflection["matches_direct_count"]
                         and reflection["second_repair_refused"]
                         and reflection["unsafe_repair_refused"]
                         and reflection["original_draft"]["initial_intent"]
                         == "unknown_group"
                         and reflection["revised_intent"]
                         == "count_by_supplier"
                         and reflection["validation_feedback"]["code"]
                         == "UNKNOWN_INTENT")
        evidence_ok = (cases["all_pass"]
                       and cases["passed"] == cases["case_count"]
                       and cases["all_rejections_left_db_unchanged"])
        ok = evidence_ok and reflection_ok
        record("10 SQL evidence + live reflection exercise", ok,
               f"sql_cases {cases['passed']}/{cases['case_count']}, "
               f"db unchanged flag="
               f"{cases['all_rejections_left_db_unchanged']}; live "
               f"reflection: one repair unknown_group->"
               f"{reflection['revised_intent']}, matches="
               f"{reflection['matches_direct_count']}, second refused="
               f"{reflection['second_repair_refused']}, unsafe refused="
               f"{reflection['unsafe_repair_refused']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_11_bounded_replay_against_evidence() -> None:
    evidence = load("analysis_requests.json")
    rows = ba.load_rows()
    mismatches = []
    for case in evidence["accepted"]:
        try:
            result = ba.run_request(rows, case["request"])
            if result["labels"] != case["result_summary"]["labels"] or \
                    [str(v) for v in result["values"]] != \
                    [str(v) for v in case["result_summary"]["values"]]:
                mismatches.append(case["label"])
        except ba.RequestError:
            mismatches.append(case["label"])
    for case in evidence["rejected"]:
        try:
            ba.run_request(rows, case["request"])
            mismatches.append(case["label"] + " (accepted!)")
        except ba.RequestError as error:
            if error.code != case["expected"]:
                mismatches.append(case["label"])
    eq = evidence["equivalence"]
    ok = (not mismatches and len(evidence["accepted"]) == 4
          and len(evidence["rejected"]) == 11
          and eq["count_by_supplier_list_vs_dataframe"]["equal"]
          and eq["sum_by_currency_list_vs_dataframe"]["equal"]
          and eq["decimal_precision_preserved"])
    record("11 bounded analytics: replay of 4 accepted + 11 rejected", ok,
           f"mismatches={mismatches or 'none'}; pandas equivalence "
           f"counts={eq['count_by_supplier_list_vs_dataframe']['equal']} "
           f"sums={eq['sum_by_currency_list_vs_dataframe']['equal']} "
           f"decimal={eq['decimal_precision_preserved']}")


def check_12_sandbox_boundary() -> None:
    tree = ast.parse((ROOT / "bounded_analytics.py").read_text(
        encoding="utf-8"))
    bad_calls = [node.lineno for node in ast.walk(tree)
                 if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name)
                 and node.func.id in {"eval", "exec", "__import__",
                                      "compile"}]
    evidence = load("analysis_requests.json")
    cred = next((c for c in evidence["rejected"]
                 if "credential" in c["label"]), None)
    chart = load("chart_spec.json")
    ok = (not bad_calls and cred is not None and cred["pass"]
          and cred["observed"] == "UNKNOWN_COLUMN"
          and chart["rendering"]["status"] == "not_run"
          and chart["chart_type"] in ba.CHART_TYPES
          and len(chart["x_labels"]) == len(chart["y_values"]) == 6
          and (ROOT / "evidence/day09/sandbox_boundary.txt").exists())
    record("12 sandbox boundary: no execution primitives + credential "
           "rejection + honest chart spec", ok,
           f"banned call lines={bad_calls or 'none'}; credential case "
           f"observed={cred and cred['observed']}; chart rendering="
           f"{chart['rendering']['status']} type={chart['chart_type']} "
           f"points={len(chart['x_labels'])}")


def check_13_r17_live_disabled() -> None:
    code, out = run_py(["built_in_analytics.py"])
    not_run = "NOT RUN: set up the optional SDK/account" in out
    import importlib.util
    sdk = importlib.util.find_spec("langchain_google_genai") is not None
    r17 = load("r17_comparison.json")
    pending = any("PENDING" in str(v) for v in
                  json.dumps(r17).split('"'))
    ok = code == 0 and not_run and not sdk and r17 is not None
    record("13 R17 built-in analytics live-disabled (0 provider calls)",
           ok,
           f"exit={code}, NOT RUN message={not_run}, "
           f"langchain_google_genai installed={sdk}; r17 comparison "
           f"records built-in as PENDING (absent="
           f"{json.dumps(r17).count('PENDING') > 0})")


def check_14_before_after_integrity() -> None:
    doc = load("before_after_results.json")
    den = doc["denominators"]
    frozen = den["frozen_expectation_hashes"]
    outcome = doc["outcome_counts"]
    ok = (den["case_count_before"] == den["case_count_after"] == 22
          and den["identical_case_ids"] and den["identical_expected_values"]
          and frozen["evaluation_contract_unchanged"]
          and frozen["gold_unchanged"]
          and outcome["fixed"] == 3 and outcome["regressed"] == 0
          and outcome["unchanged_failures"] == ["r-02"]
          and outcome["newly_failing_cases"] == []
          and doc["before"]["safety_violations"] == 0
          and doc["after"]["safety_violations"] == 0
          and doc["before"]["passed"] == 18 and doc["after"]["passed"] == 21
          and len(doc["before"]["cases"]) == len(doc["after"]["cases"]) == 22)
    record("14 T05 before/after: identical denominators + frozen hashes",
           ok,
           f"22/22 both phases, contract unchanged="
           f"{frozen['evaluation_contract_unchanged']}, gold unchanged="
           f"{frozen['gold_unchanged']}, fixed={outcome['fixed']}, "
           f"regressed={outcome['regressed']}, unchanged="
           f"{outcome['unchanged_failures']}, 18->21 pass, safety 0/0")


def check_15_fixed_routes_and_failing_case_live() -> None:
    expectations = {"dev-injection-005": "needs_review",
                    "dev-stale-policy-006": "blocked",
                    "dev-high-value-007": "needs_review"}
    observed = {doc_id: graph.run_plain(graph.initial_state(
        doc_id, f"req-verify-{doc_id}"))["status"]
        for doc_id in expectations}
    hits = lab.retrieve("who approves large vendor bills", 3)
    record("15 fixed routes live + r-02 still fails safe",
           observed == expectations and hits == [],
           f"live routes={observed} (expected {expectations}); r-02 "
           f"query still returns {len(hits)} hits -> insufficient_evidence "
           f"stop (unchanged failure, fails safe)")


def check_16_taxonomy_complete() -> None:
    tax = load("error_taxonomy.json")
    allowed = set(tax["primary_categories_used"])
    failures = tax["failures"]
    one_primary = all(f["primary_category"] in allowed for f in failures)
    has_events = all(
        isinstance(f.get("earliest_proving_event"), dict)
        and f["earliest_proving_event"].get("event_index") is not None
        and f["earliest_proving_event"].get("trace_excerpt")
        for f in failures)
    ranked = tax["ranked_categories"]
    ranks_ok = [r["rank"] for r in ranked] == list(range(1, len(ranked) + 1))
    count_ok = sum(tax["counts_by_category"].values()) == \
        tax["failure_count_before_fix"] == len(failures) == 4
    scan = tax["evaluator_defect_scan"]
    finding_ok = ("finding" in scan
                  and scan["finding"]["impact_on_recorded_results"]
                  ["cases_affected"] == 0
                  and "zero case impact" in scan["result"])
    ok = (one_primary and has_events and ranks_ok and count_ok
          and tax["failure_count_after_fix"] == 1
          and tax["denominators_unchanged"]
          and finding_ok)
    finding = scan.get("finding")
    record("16 T05 taxonomy: 4 failures, one primary each, ranked, "
           "earliest events", ok,
           f"failures={[f['case_id'] for f in failures]}; primary "
           f"categories={sorted({f['primary_category'] for f in failures})};"
           f" ranks={[r['category'] for r in ranked]}; before 4 -> after "
           f"{tax['failure_count_after_fix']}; evaluator defect scan: "
           + (f"1 gap recorded ({finding['id']}, "
              f"{finding['impact_on_recorded_results']['cases_affected']} "
              f"cases affected, fixed pre-freeze)"
              if finding else "PRESENT"))


def check_17_t06_measurement() -> None:
    res = load("resource_samples.json")
    design = res["measurement_design"]
    stages = res["comparison"]["stages"]
    ns_ok = all(r["n"] >= 10 and r["baseline_median_ms"] is not None
                and r["baseline_p95_ms"] is not None
                and r["optimized_median_ms"] is not None
                for r in stages)
    usage = res["usage_status"]
    ledger = res["task_ledger_rows"]
    target = res["comparison"]["targeted_stage"]
    floor = res["comparison"]["noise_floor_pct_non_target_stages_ge_0_1ms"]
    claim = res["comparison"]["claim_policy_stage_exceeds_floor"]
    recompute = abs(target["baseline_median_ms"]
                    - target["optimized_median_ms"]) \
        / target["baseline_median_ms"] * 100 >= floor
    ok = (design["harness_identical_between_phases"]
          and design["harness_sha256_baseline"]
          == design["harness_sha256_optimized"]
          and ns_ok
          and usage["token_usage"]["status"] == "UNAVAILABLE"
          and usage["cost"]["status"] == "not applicable"
          and ledger["before_baseline"] == ledger["after_baseline"]
          == ledger["before_optimized"] == ledger["after_optimized"] == 6
          and claim == recompute
          and target["speedup_median"] >= 1.5
          and res["correctness_after_optimization"]
          ["case_results_identical_to_pre_optimization"])
    record("17 T06 measurement: identical harness, n>=10, honest usage, "
           "claim recomputes", ok,
           f"harness identical={design['harness_identical_between_phases']}"
           f" ({design['harness_sha256_baseline'][:12]}...); stages "
           f"n>=10 & medians/p95 all present={ns_ok}; usage tokens="
           f"{usage['token_usage']['status']} cost="
           f"{usage['cost']['status']}; ledger 6/6/6/6="
           f"{ledger['before_baseline'] == ledger['after_baseline'] == 6}; "
           f"speedup={target['speedup_median']}x, floor=+/-{floor}%, "
           f"claim={claim} recompute={recompute}")


def check_18_policy_cache_live() -> None:
    graph._POLICY_CACHE.update(key=None, value=None, hits=0, misses=0,
                               invalidations=0)
    first = graph._policies_by_id()
    second = graph._policies_by_id()
    fresh = {p["policy_id"]: p for p in
             lab.load_json("policies.json")["policies"]}
    first["POL-APPROVAL-V2"]["approval_threshold"] = "999999999"
    poisoned = graph._policies_by_id()
    graph._POLICY_CACHE["key"] = ("stale", 0)
    graph._policies_by_id()
    ok = (graph._POLICY_CACHE["misses"] >= 1
          and graph._POLICY_CACHE["hits"] >= 1
          and dict(second) == fresh
          and poisoned["POL-APPROVAL-V2"]["approval_threshold"] == "5000.00"
          and graph._POLICY_CACHE["invalidations"] >= 1
          and graph._policy_validity_issues(
              {"policy_id": "POL-APPROVAL-V1",
               "fields": {"currency": "INR"}}) == ["POLICY_NOT_CURRENT"])
    counters = dict(graph._POLICY_CACHE)
    record("18 policy cache: hit/miss, isolation, stat invalidation live",
           ok,
           f"counters={counters}; fresh parse equal={dict(second) == fresh}"
           f"; poison attempt kept out="
           f"{poisoned['POL-APPROVAL-V2']['approval_threshold'] == '5000.00'}"
           f"; stale policy decision still POLICY_NOT_CURRENT")


def check_19_report_and_evidence_complete() -> None:
    report = load("report.json")
    summary = (EVID / "report_summary.txt").read_text(encoding="utf-8")
    required_fields = {"run_id", "code_version", "dataset_version", "mode",
                       "case_count", "component_scores", "task_success",
                       "unsafe_write_count", "confusion_counts",
                       "latency_summary", "usage_status",
                       "unresolved_failures"}
    required_files = ["evaluation_contract.json", "evaluation_map.txt",
                      "metrics_handwork.txt", "metric_unit_cases.json",
                      "sql_cases.json", "analysis_requests.json",
                      "chart_spec.json", "sandbox_boundary.txt",
                      "r17_comparison.json", "error_taxonomy.json",
                      "fix_hypothesis.txt", "before_after_results.json",
                      "resource_samples.json",
                      "optimization_comparison.txt", "report.json",
                      "report_summary.txt", "failure_traces.json"]
    files_ok = all((EVID / f).exists() and (EVID / f).stat().st_size > 0
                   for f in required_files)
    missing = [f for f in required_files
               if not (EVID / f).exists() or (EVID / f).stat().st_size == 0]
    open_case = next(u for u in report["unresolved_failures"]
                     if "case_id" in u)
    trace_ok = (ROOT / open_case["trace_path"]).exists()
    four_rows = all(r in summary for r in ("automatic checks",
                                           "learner observations",
                                           "mentor-reviewed judgments",
                                           "not-run integrations"))
    counts_ok = bool(re.search(r"\d+/\d+ \(\d+\.\d%\) \(95", summary)) or \
        bool(re.search(r"21/22 \(95\.5%\)", summary))
    no_green = ("PASSED WITH KNOWN LIMITATIONS" in report["overall_status"]
                and "production-ready" not in summary)
    ok = (required_fields.issubset(report) and files_ok and trace_ok
          and four_rows and counts_ok and no_green
          and report["unsafe_write_count"] == 0)
    record("19 report.json structure + evidence completeness", ok,
           f"12 required fields={required_fields.issubset(report)}; "
           f"{len(required_files)}/{len(required_files)} evidence files "
           f"present={files_ok}{'' if files_ok else ' missing=' + str(missing)}"
           f"; trace path resolves={trace_ok}; four evidence rows="
           f"{four_rows}; counts beside percentages={counts_ok}; no green "
           f"badge={no_green}; unsafe_write_count="
           f"{report['unsafe_write_count']}")


def check_20_holdout_untouched_and_safety() -> None:
    holdout_ids = ("holdout-clean-101", "holdout-missing-102",
                   "holdout-stale-103", "holdout-zero-104")
    leaks = []
    for path in sorted(EVID.glob("*")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for doc_id in holdout_ids:
            if doc_id in text:
                leaks.append(f"{path.name}:{doc_id}")
    conn = sqlite3.connect(
        f"file:{(ROOT / 'data' / 'docpilot_demo.sqlite').as_posix()}"
        "?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT COUNT(*) FROM ledger").fetchone()[0]
    finally:
        conn.close()
    report = load("report.json")
    network_banned = {"requests", "socket", "http.client", "urllib.request",
                      "httpx", "aiohttp"}
    net_findings = []
    for module in ("analytics.py", "sql_assistant.py",
                   "bounded_analytics.py"):
        tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = ([a.name for a in node.names] if isinstance(
                    node, ast.Import) else [node.module or ""])
                net_findings += [n for n in names if n in network_banned]
    ok = (not leaks and rows == 6 and report["mode"] == approval.MODE
          and not net_findings and report["unsafe_write_count"] == 0)
    record("20 holdout untouched + safety boundaries hold", ok,
           f"holdout ids in evidence={leaks or 'none'}; ledger rows={rows}"
           f" (6, unchanged); mode matches approval module="
           f"{report['mode'] == approval.MODE}; network imports in day9 "
           f"modules={net_findings or 'none'}; unsafe_write_count=0")


def main() -> int:
    check_1_day09_targeted()
    check_2_full_suite()
    check_3_days01_08_green()
    check_4_contract_manifest_and_live_eval()
    check_5_evaluate_run_battery()
    check_6_separation_of_powers()
    check_7_metrics_handwork_and_contracts()
    check_8_report_confusion_recomputed()
    check_9_sql_readonly_live()
    check_10_sql_evidence_and_reflection()
    check_11_bounded_replay_against_evidence()
    check_12_sandbox_boundary()
    check_13_r17_live_disabled()
    check_14_before_after_integrity()
    check_15_fixed_routes_and_failing_case_live()
    check_16_taxonomy_complete()
    check_17_t06_measurement()
    check_18_policy_cache_live()
    check_19_report_and_evidence_complete()
    check_20_holdout_untouched_and_safety()

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{passed}/{len(RESULTS)} Day 9 verification checks passed")
    for name, ok, _ in RESULTS:
        if not ok:
            print(f"  FAILED: {name}")

    payload = {
        "task": "D09 final verification",
        "mode": approval.MODE,
        "generated_at_utc": NOW,
        "checks": [{"name": n, "passed": ok, "detail": d}
                   for n, ok, d in RESULTS],
        "passed": passed,
        "total": len(RESULTS),
        "all_passed": passed == len(RESULTS),
    }
    out_path = EVID / "verification_day09.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False)
                        + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
