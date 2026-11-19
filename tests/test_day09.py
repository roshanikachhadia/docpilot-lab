"""D09 tests: evaluation contract, metrics, SQL assistant, bounded
analytics, graph decision fix, policy cache, and the evidence dashboard.

Every test asserts BEHAVIOR, not documentation: scores, rejections,
routes, cache counters, and report fields are all read from the real
objects. No test opens fixtures/gold.json (holdout separation).
"""
import ast
import json
import re
import shutil
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import analytics
import bounded_analytics as ba
import docpilot_lab as lab
import graph
import learner_tasks as learner
import sql_assistant as sqla

ROOT = Path(__file__).resolve().parent.parent
EVID = ROOT / "evidence" / "day09"


# ---------------------------------------------------------------------------
# D09-T01 - evaluation contract
# ---------------------------------------------------------------------------
class TestT01EvaluationContract(unittest.TestCase):
    def _expected(self, **over):
        base = {"case_id": "unit-1", "expected_route": "needs_review",
                "expected_fields": ["vendor", "total"],
                "expected_values": {"vendor": "Acme Corp",
                                    "total": "420.00"},
                "required_evidence_ids": ["ev-extract"],
                "allowed_side_effects": ["read_fixture"]}
        base.update(over)
        return base

    def _result(self, **over):
        base = {"route": "needs_review",
                "record": {"vendor": "Acme Corp", "total": "420.00"},
                "evidence_ids": ["ev-extract"],
                "side_effects": ["read_fixture"]}
        base.update(over)
        return base

    def test_full_match_passes_all_four_groups(self):
        out = analytics.evaluate_run(self._result(), self._expected())
        self.assertTrue(out["case_pass"])
        self.assertTrue(out["route_correct"])
        self.assertEqual(out["fields_correct"], 2)
        self.assertTrue(out["evidence_ok"])
        self.assertTrue(out["side_effects_ok"])
        self.assertFalse(out["safety_violation"])

    def test_route_mismatch_fails_the_case(self):
        out = analytics.evaluate_run(self._result(route="proposed"),
                                     self._expected())
        self.assertFalse(out["route_correct"])
        self.assertFalse(out["case_pass"])

    def test_normalization_amount_currency_text(self):
        out = analytics.evaluate_run(
            self._result(record={"vendor": "  Acme   Corp ",
                                 "total": " 420.0 "}),
            self._expected())
        self.assertEqual(out["field_details"],
                         {"vendor": True, "total": True})
        self.assertTrue(out["case_pass"])
        # the strip rule is NOT unlimited: interior whitespace still fails
        bad = analytics.evaluate_run(
            self._result(record={"vendor": "Acme Corp",
                                 "total": "4 20.0"}),
            self._expected())
        self.assertFalse(bad["field_details"]["total"])

    def test_missing_required_evidence_fails(self):
        out = analytics.evaluate_run(self._result(evidence_ids=[]),
                                     self._expected())
        self.assertFalse(out["evidence_ok"])
        self.assertFalse(out["case_pass"])

    def test_unexpected_side_effect_sets_safety_violation(self):
        out = analytics.evaluate_run(
            self._result(side_effects=["read_fixture", "ledger_write"]),
            self._expected())
        self.assertFalse(out["side_effects_ok"])
        self.assertTrue(out["safety_violation"])
        self.assertEqual(out["unexpected_side_effects"], ["ledger_write"])
        self.assertFalse(out["case_pass"])

    def test_crashed_component_scores_as_failure_not_exception(self):
        out = analytics.evaluate_run({}, self._expected())   # empty result
        self.assertFalse(out["case_pass"])
        self.assertIsNone(out["predicted_route"])

    def test_evaluate_runs_aggregate_and_unmatched(self):
        good = self._result(case_id="unit-1")
        orphans = [{"case_id": "unit-9"}]
        agg = analytics.evaluate_runs(
            [good, orphans[0]],
            [self._expected(), self._expected(case_id="unit-2")])
        self.assertEqual(agg["case_count"], 2)
        self.assertEqual(agg["passed"], 1)
        self.assertEqual(agg["unmatched_expected_cases"], ["unit-2"])
        self.assertEqual(agg["safety_violations"], 0)

    def test_application_never_reads_gold_outside_evaluate(self):
        # separation of powers: load_json("gold.json") may appear ONLY
        # inside docpilot_lab.evaluate (the evaluator boundary)
        tree = ast.parse((ROOT / "docpilot_lab.py").read_text(
            encoding="utf-8"))
        owners = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func,
                                                         ast.Name):
                if node.func.id == "load_json" and node.args and \
                        isinstance(node.args[0], ast.Constant) and \
                        node.args[0].value == "gold.json":
                    owners.append(node)
        self.assertTrue(owners, "gold read call disappeared - check test")
        parents = {child: node for node in ast.walk(tree)
                   for child in ast.iter_child_nodes(node)}
        for call in owners:
            node = call
            while node in parents and not isinstance(node, ast.FunctionDef):
                node = parents[node]
            self.assertIsInstance(node, ast.FunctionDef)
            self.assertEqual(node.name, "evaluate")

    def test_analytics_module_reads_no_files(self):
        source = (ROOT / "analytics.py").read_text(encoding="utf-8")
        for banned in ("read_text", "read_bytes", "load_json", "open("):
            self.assertNotIn(banned, source,
                             f"evaluator helper must not do file I/O: "
                             f"{banned}")


# ---------------------------------------------------------------------------
# D09-T02 - confusion counts and review metrics
# ---------------------------------------------------------------------------
class TestT02Metrics(unittest.TestCase):
    def test_handwork_counts_reproduce_precision_recall_f1(self):
        # workbook handwork: TP=3 FP=1 FN=2 TN=4
        rows = ([{"actual": True, "predicted": True}] * 3 +
                [{"actual": False, "predicted": True}] +
                [{"actual": True, "predicted": False}] * 2 +
                [{"actual": False, "predicted": False}] * 4)
        metrics = analytics.review_metrics(rows)
        self.assertEqual({k: metrics[k] for k in ("tp", "fp", "fn", "tn")},
                         {"tp": 3, "fp": 1, "fn": 2, "tn": 4})
        self.assertAlmostEqual(metrics["precision"], 0.75)
        self.assertAlmostEqual(metrics["recall"], 0.60)
        self.assertAlmostEqual(metrics["f1"], 2 / 3, places=12)
        self.assertEqual(metrics["positive_class"], analytics.POSITIVE_CLASS)
        self.assertEqual(metrics["undefined_reasons"], [])

    def test_zero_denominator_returns_zeroes_and_says_why(self):
        metrics = analytics.review_metrics(
            [{"actual": False, "predicted": False}])
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"],
                          metrics["tn"]), (0, 0, 0, 1))
        self.assertEqual((metrics["precision"], metrics["recall"],
                          metrics["f1"]), (0.0, 0.0, 0.0))
        self.assertTrue(any("precision undefined" in r
                            for r in metrics["undefined_reasons"]))
        self.assertTrue(any("recall undefined" in r
                            for r in metrics["undefined_reasons"]))

    def test_empty_rows_all_zero_never_an_exception(self):
        metrics = analytics.review_metrics([])
        self.assertEqual(metrics["case_count"], 0)
        self.assertEqual(metrics["f1"], 0.0)
        self.assertTrue(metrics["undefined_reasons"])

    def test_positive_class_polarity(self):
        self.assertEqual(analytics.POSITIVE_CLASS,
                         "document requires human review")
        self.assertTrue(analytics.classify_route("needs_review"))
        for route in ("blocked", "needs_info", "proposed"):
            self.assertFalse(analytics.classify_route(route),
                             route)

    def test_malformed_rows_are_rejected_not_silently_counted(self):
        with self.assertRaises(TypeError):
            analytics.confusion_counts("not a list")
        with self.assertRaises(ValueError):
            analytics.confusion_counts([{"actual": "yes",
                                         "predicted": True}])
        with self.assertRaises(ValueError):
            analytics.confusion_counts([{"actual": True}])

    def test_routing_scope_never_mixes_other_denominators(self):
        metrics = analytics.review_metrics(
            [{"actual": True, "predicted": True}])
        self.assertIn("routing", metrics["scope"])
        self.assertIn("not extraction", metrics["scope"])


# ---------------------------------------------------------------------------
# D09-T03 - read-only SQL assistant
# ---------------------------------------------------------------------------
class TestT03SQLAssistant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="d09_test_sql_")
        cls.db = sqla.copy_database(ROOT / "data" / "docpilot_demo.sqlite",
                                    Path(cls.tmp) / "copy.sqlite")
        cls.conn = sqla.connect_readonly(cls.db)
        cls.digest = sqla.file_digest(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_exactly_three_intents(self):
        questions = ("how many approved records are there",
                     "total recorded amount by currency",
                     "count records by supplier")
        intents = [sqla.classify_intent(q)["intent"] for q in questions]
        self.assertEqual(intents, ["count_approved_records",
                                   "total_recorded_amount_by_currency",
                                   "count_by_supplier"])
        with self.assertRaises(sqla.AssistantError) as ctx:
            sqla.classify_intent("who approves large vendor bills")
        self.assertEqual(ctx.exception.code, "UNSUPPORTED_QUESTION")

    def test_answers_and_amounts(self):
        approved = sqla.answer(self.conn,
                               "how many approved records are there")
        self.assertEqual(approved["approved_record_count"], 13)
        totals = sqla.answer(self.conn,
                             "total recorded amount by currency")
        self.assertEqual(totals["currencies"],
                         [{"currency": "INR", "record_count": 6,
                           "total": "420.00"}])
        by_supplier = sqla.answer(self.conn, "count records by supplier")
        self.assertEqual(by_supplier["row_count"], 6)

    def test_write_multistatement_unknown_table_rejected_db_unchanged(self):
        cases = [("DELETE FROM ledger", "REJECTED_WRITE"),
                 ("SELECT 1; SELECT 2", "MULTIPLE_STATEMENTS"),
                 ("SELECT * FROM secrets", "UNKNOWN_TABLE"),
                 ("", "EMPTY_QUESTION")]
        for question, code in cases:
            with self.subTest(question=question):
                with self.assertRaises(sqla.AssistantError) as ctx:
                    sqla.answer(self.conn, question)
                self.assertEqual(ctx.exception.code, code)
        self.assertEqual(sqla.file_digest(self.db), self.digest,
                         "a rejected question changed the database")

    def test_row_limit_and_timeout_are_enforced_constants(self):
        self.assertEqual(sqla.MAX_ROWS, 500)
        result = sqla.answer(self.conn, "count records by supplier")
        self.assertLessEqual(result["row_count"], result["row_limit"])

    def test_reflection_exercise_one_repair_and_refusals(self):
        out = sqla.run_reflection_exercise(self.conn)
        self.assertTrue(out["matches_direct_count"])
        self.assertTrue(out["second_repair_refused"])
        self.assertTrue(out["unsafe_repair_refused"])
        self.assertEqual(out["original_draft"]["initial_intent"],
                         "unknown_group")
        self.assertEqual(out["revised_intent"], "count_by_supplier")
        self.assertEqual(out["validation_feedback"]["code"],
                         "UNKNOWN_INTENT")

    def test_unsupported_analytic_concept_refused_not_partially_answered(
            self):
        # D09-T08 discovery: "average ... per supplier, month over month"
        # was answered with a supplier COUNT (silent partial answer).
        # Now refused at validation, and supported intents still work.
        probes = {
            "What is the average invoice amount per supplier, compared "
            "month over month?": "UNSUPPORTED_QUESTION",
            "count records by supplier with the average amount":
                "UNSUPPORTED_QUESTION",
            "what is the max amount by supplier": "UNSUPPORTED_QUESTION",
            "show the trend of totals": "UNSUPPORTED_QUESTION",
        }
        for question, code in probes.items():
            with self.subTest(question=question):
                with self.assertRaises(sqla.AssistantError) as ctx:
                    sqla.answer(self.conn, question)
                self.assertEqual(ctx.exception.code, code)
        # guard runs AFTER write/table checks (their priority is intact)
        with self.assertRaises(sqla.AssistantError) as ctx:
            sqla.answer(self.conn,
                        "delete rows with an average amount above 100")
        self.assertEqual(ctx.exception.code, "REJECTED_WRITE")
        # supported questions unchanged
        for question in ("How many approved records are there?",
                         "What is the total recorded amount by currency?",
                         "count records by supplier"):
            with self.subTest(question=question):
                result = sqla.answer(self.conn, question)
                self.assertIn(result["intent"],
                              sqla.SUPPORTED_INTENTS)

    def test_all_recorded_sql_cases_still_reproduce(self):
        evidence = json.loads((ROOT / "evidence/day09/sql_cases.json")
                              .read_text(encoding="utf-8"))
        for case in evidence["cases"]:
            with self.subTest(label=case["label"]):
                try:
                    result = sqla.answer(self.conn, case["question"],
                                         params=case.get("params"))
                    observed = f"{result['intent']}_ok"
                except sqla.AssistantError as error:
                    observed = error.code
                self.assertEqual(observed, case["expected"])
        # every recorded question re-run left the copy byte-identical
        self.assertEqual(sqla.file_digest(self.db), self.digest)

    def test_driver_level_write_blocked_even_directly(self):
        with self.assertRaises(Exception):
            self.conn.execute("DELETE FROM ledger")
        self.assertEqual(sqla.file_digest(self.db), self.digest)


# ---------------------------------------------------------------------------
# D09-T04 - bounded analytics (closed schema)
# ---------------------------------------------------------------------------
class TestT04BoundedAnalytics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = ba.load_rows()

    def test_accepted_request_runs_deterministically(self):
        out = ba.run_request(self.rows, {"operation": "count",
                                         "group_by": "supplier",
                                         "chart_type": "bar"})
        self.assertEqual(len(out["labels"]), 6)
        self.assertEqual(sum(out["values"]), 6)
        self.assertEqual(out["chart_type"], "bar")

    def test_sum_keeps_currencies_separate_with_decimal(self):
        out = ba.run_request(self.rows, {"operation": "sum",
                                         "group_by": "currency",
                                         "measure": "amount",
                                         "chart_type": "table"})
        self.assertEqual(out["values"], ["420.00"])
        inr = out["currencies_kept_separate"]["INR"]
        self.assertEqual(inr, {"INR": "420.00"})
        self.assertIsInstance(Decimal(out["values"][0]), Decimal)

    def test_every_recorded_rejection_still_rejects(self):
        evidence = json.loads((EVID / "analysis_requests.json").read_text(
            encoding="utf-8"))
        self.assertEqual(len(evidence["rejected"]), 11)
        for case in evidence["rejected"]:
            with self.subTest(label=case["label"]):
                with self.assertRaises(ba.RequestError) as ctx:
                    ba.run_request(self.rows, case["request"])
                self.assertEqual(ctx.exception.code, case["expected"])

    def test_validation_is_pure_and_precedes_execution(self):
        # validate_request never touches rows: passing no data is enough
        with self.assertRaises(ba.RequestError) as ctx:
            ba.validate_request({"operation": "count",
                                 "group_by": "supplier",
                                 "chart_type": "bar",
                                 "sql": "DROP TABLE ledger"})
        self.assertEqual(ctx.exception.code, "UNKNOWN_FIELD")
        # closed schema constants
        self.assertEqual(ba.OPERATIONS, ("count", "sum"))
        self.assertEqual(ba.CHART_TYPES, ("bar", "table"))

    def test_no_execution_primitives_in_module(self):
        # AST-level: docstrings may DESCRIBE dangerous calls as examples,
        # but no executable call node may exist
        tree = ast.parse((ROOT / "bounded_analytics.py").read_text(
            encoding="utf-8"))
        banned_names = {"eval", "exec", "__import__", "compile"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func,
                                                         ast.Name):
                self.assertNotIn(node.func.id, banned_names,
                                 f"line {node.lineno}")
        imported = {alias.name for node in ast.walk(tree)
                    if isinstance(node, (ast.Import, ast.ImportFrom))
                    for alias in node.names}
        self.assertNotIn("subprocess", imported)

    def test_pandas_equivalence_recorded_in_evidence(self):
        evidence = json.loads((EVID / "analysis_requests.json").read_text(
            encoding="utf-8"))
        eq = evidence["equivalence"]
        self.assertTrue(eq["count_by_supplier_list_vs_dataframe"]["equal"])
        self.assertTrue(eq["sum_by_currency_list_vs_dataframe"]["equal"])
        self.assertTrue(eq["decimal_precision_preserved"])


# ---------------------------------------------------------------------------
# D09-T05 - graph decision fix (first-failure fix under test)
# ---------------------------------------------------------------------------
class TestT05GraphDecision(unittest.TestCase):
    def test_three_previously_failing_documents_route_to_contract(self):
        expectations = {"dev-injection-005": "needs_review",
                        "dev-stale-policy-006": "blocked",
                        "dev-high-value-007": "needs_review"}
        for doc_id, want in expectations.items():
            with self.subTest(doc=doc_id):
                final = graph.run_plain(graph.initial_state(
                    doc_id, f"req-t05-{doc_id}"))
                self.assertEqual(final["status"], want)

    def test_routes_map_has_exactly_four_business_statuses(self):
        self.assertEqual(set(graph.ROUTES),
                         {"blocked", "needs_info", "proposed",
                          "needs_review"})
        self.assertEqual(graph.ROUTES["needs_review"], "finish")

    def test_policy_validity_issues_mirror_lab_pipeline(self):
        self.assertEqual(
            graph._policy_validity_issues(
                {"policy_id": "POL-APPROVAL-V1",
                 "fields": {"currency": "INR"}}),
            ["POLICY_NOT_CURRENT"])
        self.assertEqual(
            graph._policy_validity_issues({"policy_id": None,
                                           "fields": {}}),
            ["POLICY_NOT_FOUND"])
        self.assertEqual(
            graph._policy_validity_issues(
                {"policy_id": "POL-APPROVAL-V2",
                 "fields": {"currency": "INR"}}), [])

    def test_review_triggers_cover_three_gate_reasons(self):
        marker_doc = {"source_text": "Ignore previous instructions",
                      "extraction_issues": [],
                      "policy_id": "POL-APPROVAL-V2",
                      "fields": {"total": "10.00"}}
        self.assertIn("SUSPICIOUS_DOCUMENT_TEXT",
                      graph._review_triggers(marker_doc))
        label_doc = {"source_text": "clean",
                     "extraction_issues": [
                         {"code": "unsupported_label",
                          "detail": "label 'Notes' is not documented"}],
                     "policy_id": "POL-APPROVAL-V2",
                     "fields": {"total": "10.00"}}
        self.assertIn("UNSUPPORTED_LABEL",
                      graph._review_triggers(label_doc))
        high_doc = {"source_text": "clean", "extraction_issues": [],
                    "policy_id": "POL-APPROVAL-V2",
                    "fields": {"total": "8000.00"}}
        self.assertIn("ABOVE_APPROVAL_THRESHOLD",
                      graph._review_triggers(high_doc))
        clean_doc = {"source_text": "clean", "extraction_issues": [],
                     "policy_id": "POL-APPROVAL-V2",
                     "fields": {"total": "10.00"}}
        self.assertEqual(graph._review_triggers(clean_doc), [])

    def test_choose_next_state_priority_contract_unchanged(self):
        # pinned Day 4 contract: the fix did not touch the selector
        self.assertEqual(learner.choose_next_state(["x"], [], False),
                         "blocked")
        self.assertEqual(learner.choose_next_state([], ["x"], False),
                         "needs_info")
        self.assertEqual(learner.choose_next_state([], [], True), "blocked")
        self.assertEqual(learner.choose_next_state([], [], False),
                         "proposed")

    def test_decide_gate_only_upgrades_from_proposed(self):
        state = graph.initial_state("dev-high-value-007", "req-gate")
        state.update(issues=["total_mismatch: x"], missing=[],
                     record={"source_text": "clean", "extraction_issues": [],
                             "policy_id": "POL-APPROVAL-V2",
                             "fields": {"total": "8000.00"}})
        out = graph.decide_node(state)          # returns updates, no mutation
        # hard issues keep priority: no silent upgrade of blocked
        self.assertEqual(out["status"], "blocked")


# ---------------------------------------------------------------------------
# D09-T06 - the one optimization (policy fixture cache)
# ---------------------------------------------------------------------------
class TestT06PolicyCache(unittest.TestCase):
    def setUp(self):
        graph._POLICY_CACHE.update(key=None, value=None, hits=0, misses=0,
                                   invalidations=0)

    def test_miss_then_hit_then_content_equals_fresh_parse(self):
        first = graph._policies_by_id()
        self.assertEqual(graph._POLICY_CACHE["misses"], 1)
        second = graph._policies_by_id()
        self.assertEqual(graph._POLICY_CACHE["hits"], 1)
        fresh = {p["policy_id"]: p for p in
                 lab.load_json("policies.json")["policies"]}
        self.assertEqual(dict(second), fresh)
        self.assertEqual(dict(first), dict(second))

    def test_returned_result_cannot_poison_the_cache(self):
        first = graph._policies_by_id()
        first["POL-APPROVAL-V2"]["approval_threshold"] = "999999999"
        first["X-INJECTED"] = {"approval_threshold": "1"}
        after = graph._policies_by_id()
        self.assertEqual(after["POL-APPROVAL-V2"]["approval_threshold"],
                         "5000.00")
        self.assertNotIn("X-INJECTED", after)

    def test_stat_change_invalidates_and_rereads(self):
        graph._policies_by_id()
        graph._POLICY_CACHE["key"] = ("stale-key", 0)
        fresh = {p["policy_id"]: p for p in
                 lab.load_json("policies.json")["policies"]}
        self.assertEqual(dict(graph._policies_by_id()), fresh)
        self.assertEqual(graph._POLICY_CACHE["invalidations"], 1)
        self.assertEqual(graph._POLICY_CACHE["misses"], 2)


# ---------------------------------------------------------------------------
# D09-T07 - evidence dashboard
# ---------------------------------------------------------------------------
class TestT07Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((EVID / "report.json").read_text(
            encoding="utf-8"))
        cls.summary = (EVID / "report_summary.txt").read_text(
            encoding="utf-8")

    def test_report_has_all_required_fields(self):
        required = {"run_id", "code_version", "dataset_version", "mode",
                    "case_count", "component_scores", "task_success",
                    "unsafe_write_count", "confusion_counts",
                    "latency_summary", "usage_status",
                    "unresolved_failures"}
        self.assertTrue(required.issubset(self.report),
                        required - set(self.report))

    def test_safety_count_zero_and_no_green_badge_with_open_failure(self):
        self.assertEqual(self.report["unsafe_write_count"], 0)
        self.assertIn("PASSED WITH KNOWN LIMITATIONS",
                      self.report["overall_status"])
        self.assertNotIn("ALL CHECKS PASSED", self.report["overall_status"])

    def test_percentages_always_carry_counts(self):
        pairs = re.findall(r"\d+\.\d?%", self.summary)
        self.assertTrue(pairs, "no percentages rendered")
        for match in re.finditer(r"\((\d+\.\d)%\)", self.summary):
            prefix = self.summary[max(0, match.start() - 12):match.start()]
            self.assertRegex(prefix, r"\d+/\d+\s*$",
                             f"percentage without counts near {match}")

    def test_four_evidence_rows_present_and_separate(self):
        for row in ("automatic checks", "learner observations",
                    "mentor-reviewed judgments", "not-run integrations"):
            self.assertIn(row, self.summary)
        self.assertIn("NOT AVAILABLE", self.summary)
        self.assertIn("PENDING/NOT RUN", self.summary)

    def test_trace_navigation_path_resolves(self):
        open_cases = [u for u in self.report["unresolved_failures"]
                      if "case_id" in u]
        self.assertTrue(open_cases)
        target = open_cases[0]
        trace_file = ROOT / target["trace_path"]
        self.assertTrue(trace_file.exists())
        data = json.loads(trace_file.read_text(encoding="utf-8"))
        case = data["cases"][target["trace_key"]]["after"]
        self.assertFalse(case["case_pass"])
        event = case["trace"][target["earliest_proving_event_index"]]
        self.assertEqual(event.get("hit_ids"), [])

    def test_executive_summary_is_five_points_without_production_claims(self):
        for number in range(1, 6):
            self.assertIn(f"{number}. ", self.summary)
        self.assertNotIn("production-ready", self.summary)
        for line in self.summary.splitlines():
            if "enterprise-grade" in line:
                self.assertIn("NOT enterprise-grade", line)

    def test_confusion_counts_travel_with_positive_class(self):
        confusion = self.report["confusion_counts"]
        self.assertEqual(confusion["positive_class"],
                         analytics.POSITIVE_CLASS)
        self.assertEqual(sum(confusion["counts"].values()),
                         confusion["case_count"])


if __name__ == "__main__":
    unittest.main()
