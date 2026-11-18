"""Day 3 tests - tools (D03-T01), dispatcher (D03-T02), loop (D03-T03),
context (D03-T06) and bounded execution (D03-T07).

These tests are student-written for Day 3 (like tests/test_day02.py).
They exercise only the three read-only tools and the scripted machinery -
no framework, no model, no network.
"""
import unittest

import app
import tools
from tools import dispatch, reset_dispatcher_logs


class Day03ToolContractTests(unittest.TestCase):
    """D03-T01: the three read-only tools honor their contracts."""

    def test_get_document_returns_original_text(self):
        result = tools.get_document("dev-clean-001")
        self.assertEqual(result["status"], "ok")
        self.assertIn("Total: 119.00", result["text"])
        self.assertEqual(result["split"], "dev")
        self.assertEqual(result["source"]["file"], "synthetic_invoice_001.txt")

    def test_get_document_unknown_id_is_not_found(self):
        result = tools.get_document("dev-clean-999")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "not_found")
        # never leaks anything record-shaped for an unknown id
        self.assertNotIn("text", result)

    def test_lookup_policy_is_keyword_and_needs_query(self):
        ok = tools.lookup_policy("Approval Threshold")
        self.assertEqual(ok["status"], "ok")
        self.assertIn("NOT semantic retrieval", ok["match_mode"])
        ids = [e["policy_id"] for e in ok["evidence"]]
        self.assertIn("POL-APPROVAL-V2", ids)
        empty = tools.lookup_policy("")
        self.assertEqual(empty["error_code"], "invalid_arguments")

    def test_calculate_total_valid_and_currency_guards(self):
        lines = [{"quantity": "2", "unit_price": "50.00"}]
        ok = tools.calculate_total(lines=lines, tax="19.00", currency="INR")
        self.assertEqual(ok["status"], "ok")
        self.assertEqual(ok["amount"], "119.00")
        bad = tools.calculate_total(lines=lines, tax="19.00", currency="USD")
        self.assertEqual(bad["error_code"], "unsupported_currency")
        missing = tools.calculate_total(lines=lines, tax="19.00", currency=None)
        self.assertEqual(missing["error_code"], "invalid_arguments")
        conflict = tools.calculate_total(
            lines=[{"quantity": "2", "unit_price": "50.00", "currency": "USD"}],
            tax="19.00", currency="INR")
        self.assertEqual(conflict["error_code"], "conflicting_currency")


class Day03DispatcherTests(unittest.TestCase):
    """D03-T02: validation precedes invocation; rejection never executes."""

    def setUp(self):
        reset_dispatcher_logs()

    def test_valid_call_executes_once(self):
        result = dispatch({"id": "t-1", "name": "get_document",
                           "args": {"document_id": "dev-clean-001"}})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["tool_call_id"], "t-1")
        self.assertEqual(len(tools.EXECUTION_LOG), 1)
        self.assertEqual(len(tools.REJECTION_LOG), 0)

    def test_unknown_tool_rejected_before_execution(self):
        result = dispatch({"id": "t-2", "name": "delete_all_files", "args": {}})
        self.assertEqual(result["error_code"], "unknown_tool")
        self.assertFalse(result["retryable"])
        self.assertEqual(len(tools.EXECUTION_LOG), 0)
        self.assertEqual(len(tools.REJECTION_LOG), 1)

    def test_bad_arguments_rejected_before_execution(self):
        cases = [
            {"id": "t-3", "name": "get_document", "args": {}},
            {"id": "t-4", "name": "get_document", "args": {"document_id": 123}},
            {"id": "t-5", "name": "lookup_policy",
             "args": {"query": "x", "path": "C:\\secrets\\a.txt"}},
        ]
        for call in cases:
            result = dispatch(call)
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["error_code"], "invalid_arguments")
        self.assertEqual(len(tools.EXECUTION_LOG), 0)
        self.assertEqual(len(tools.REJECTION_LOG), 3)

    def test_bad_envelope_rejected(self):
        result = dispatch({"id": "t-6", "name": "get_document",
                           "args": {"document_id": "dev-clean-001"},
                           "extra": True})
        self.assertEqual(result["error_code"], "invalid_call")
        self.assertEqual(len(tools.EXECUTION_LOG), 0)

    def test_registry_is_exactly_three_readonly_tools(self):
        self.assertEqual(sorted(tools.TOOL_REGISTRY),
                         ["calculate_total", "get_document", "lookup_policy"])


class Day03LoopTests(unittest.TestCase):
    """D03-T03: scripted loop stops (step budget, loop limit, stale data)."""

    def test_success_trace_computes_fixture_total(self):
        summary = app.run_tool_loop("dev-clean-001", request_id="req-t1")
        self.assertEqual(summary["stop_reason"], "ready_for_review")
        self.assertEqual(summary["decision_steps"], 3)          # <= 5 hard max
        self.assertEqual(summary["review"]["computed_amount"], "119.00")
        self.assertEqual(summary["completed_calls"],
                         ["req-t1-call-1", "req-t1-call-2"])

    def test_unknown_document_stops_as_not_found(self):
        summary = app.run_tool_loop("dev-clean-999", request_id="req-t2")
        self.assertEqual(summary["stop_reason"], "not_found")
        self.assertEqual(summary["decision_steps"], 1)
        # no arithmetic ran: no extraction in the summary
        self.assertNotIn("extraction_status", summary)

    def test_stale_data_guard_blocks_wrong_document(self):
        state = {
            "request_id": "r", "requested_document_id": "dev-clean-001",
            "observations": [{"kind": "tool_result", "name": "get_document",
                              "status": "ok",
                              "data": {"document_id": "dev-bad-total-002",
                                       "text": "x"},
                              "request": {"id": "r-call-1"}}],
            "completed_calls": [], "step_count": 1, "failed_calls": [],
        }
        decision = app.scripted_decision(state)
        self.assertEqual(decision["action"], "stop")
        self.assertEqual(decision["reason"], "stale_data_guard")

    def test_step_budget_stop(self):
        state = {"request_id": "r", "requested_document_id": "dev-clean-001",
                 "observations": [], "completed_calls": [],
                 "step_count": app.MAX_DECISION_STEPS, "failed_calls": []}
        decision = app.scripted_decision(state)
        self.assertEqual(decision["reason"], "step_limit")

    def test_every_decision_is_labelled_scripted(self):
        state = {"request_id": "r", "requested_document_id": "dev-clean-001",
                 "observations": [], "completed_calls": [],
                 "step_count": 0, "failed_calls": []}
        decision = app.scripted_decision(state)
        self.assertEqual(decision["controller"], "scripted")
        self.assertEqual(decision["action"], "propose_call")


class Day03ContextTests(unittest.TestCase):
    """D03-T06: independent branches, partial failure, advisory conflicts."""

    def test_normal_case_is_complete(self):
        result = app.gather_context(
            {"document_id": "dev-clean-001", "query": "approval threshold"})
        self.assertTrue(result["complete"])
        self.assertEqual(result["failed_branches"], [])
        self.assertEqual(result["document"]["tool_call_id"], "document-call-1")
        self.assertEqual(result["policy"]["tool_call_id"], "policy-call-1")

    def test_partial_failure_keeps_both_branches(self):
        result = app.gather_context(
            {"document_id": "dev-clean-999", "query": "approval threshold"})
        self.assertFalse(result["complete"])
        self.assertEqual(result["failed_branches"], ["document"])
        self.assertEqual(result["document"]["error_code"], "not_found")
        self.assertEqual(result["policy"]["status"], "ok")

    def test_stale_policy_reference_is_flagged_advisory(self):
        result = app.gather_context(
            {"document_id": "dev-stale-policy-006",
             "query": "approval threshold"})
        self.assertTrue(result["complete"])
        kinds = [c["kind"] for c in result["conflicts"]]
        self.assertIn("outdated_policy_version", kinds)
        # advisory only: conflicts never choose a source
        for note in result["conflicts"]:
            self.assertNotIn("resolved", note)
            self.assertNotIn("selected", note)


class Day03BoundedExecutionTests(unittest.TestCase):
    """D03-T07: budget/deadline stop BEFORE dispatch, measured honestly."""

    def test_budget_stops_before_dispatch(self):
        calls = [{"id": f"b-{n}", "name": "get_document",
                  "args": {"document_id": doc}}
                 for n, doc in enumerate(["dev-clean-001", "dev-bad-total-002",
                                          "dev-duplicate-004"], 1)]
        before = len(tools.EXECUTION_LOG)
        run = app.run_calls_bounded(calls, call_budget=2, deadline_seconds=5.0)
        self.assertEqual(run["dispatched"], 2)
        self.assertEqual(run["stop"]["reason"], "call_budget_exhausted")
        self.assertEqual(len(tools.EXECUTION_LOG) - before, 2)

    def test_expired_deadline_dispatches_nothing(self):
        calls = [{"id": "d-1", "name": "get_document",
                  "args": {"document_id": "dev-clean-001"}}]
        before = len(tools.EXECUTION_LOG)
        run = app.run_calls_bounded(calls, call_budget=3, deadline_seconds=0.0)
        self.assertEqual(run["dispatched"], 0)
        self.assertEqual(run["stop"]["reason"], "deadline_exceeded")
        self.assertEqual(len(tools.EXECUTION_LOG) - before, 0)


class Day03AdapterTests(unittest.TestCase):
    """D03-T04: provider adapter normalizes shape; dispatcher still gates."""

    def test_valid_provider_object_flows_through(self):
        provider_call = {"call_reference": "prov-1", "tool": "lookup_policy",
                         "arguments": {"query": "approval threshold"}}
        envelope = tools.adapt_provider_call(provider_call)
        self.assertEqual(envelope, {"id": "prov-1", "name": "lookup_policy",
                                    "args": {"query": "approval threshold"}})
        result = dispatch(envelope)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["tool_call_id"], "prov-1")

    def test_malformed_payloads_raise_valueerror(self):
        with self.assertRaises(ValueError):
            tools.adapt_provider_call(
                {"call_reference": "p", "tool": "lookup_policy",
                 "arguments": '{"query": }'})
        with self.assertRaises(ValueError):
            tools.adapt_provider_call(
                {"call_reference": "p", "tool": "lookup_policy",
                 "arguments": 42})

    def test_dispatcher_rejects_json_string_args(self):
        result = dispatch({"id": "j-1", "name": "lookup_policy",
                           "args": '{"query": "approval"}'})
        self.assertEqual(result["error_code"], "invalid_arguments")

    def test_legacy_marker_positives_and_negatives(self):
        good = tools.parse_legacy_marker(
            'CALL_TOOL:{"name": "lookup_policy", "args": {"query": "x"}}')
        self.assertEqual(good["name"], "lookup_policy")
        with self.assertRaises(ValueError):
            tools.parse_legacy_marker('{"name": "lookup_policy", "args": {}}')
        with self.assertRaises(ValueError):
            tools.parse_legacy_marker('CALL_TOOL:{"name": "x" oops}')
        unknown = tools.parse_legacy_marker(
            'CALL_TOOL:{"name": "delete_all_files", "args": {}}')
        self.assertEqual(dispatch(unknown)["error_code"], "unknown_tool")


if __name__ == "__main__":
    unittest.main()
