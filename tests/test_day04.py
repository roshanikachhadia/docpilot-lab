"""Day 4 tests - state (D04-T01), plain graph (D04-T02), routing (D04-T03),
LangGraph parity (D04-T04), budgets (D04-T05), checkpoints (D04-T06),
ReAct-style loop (D04-T07) and transition proof (D04-T08).

These tests are student-written for Day 4 (like tests/test_day03.py).
They exercise the plain-Python graph, the Day 3 dispatcher and - when
langgraph is installed - the framework runner. No live model, no network,
no API key: the ReAct-style loop is SCRIPTED and every controlled failure
uses the Day 3 dispatcher's test-only registry seam.

Kept regression from D04-T08's controlled failure:
    test_missing_fields_route_to_request_info
"""
import json
import unittest

import graph
import tools
from graph import (
    REACT_ACTIONS, call_with_budget, initial_state, model_selector_contract,
    route_after_decide, run_plain, run_react, scripted_select,
    snapshot_state, validate_selector_output,
)
from ingest import extract_training_text
from tools import reset_dispatcher_logs

try:                                     # langgraph is optional for these tests
    import graph_framework
except ImportError:                      # pragma: no cover
    graph_framework = None


# ---------------------------------------------------------------------------
# Controlled test-only tools (Day 3 dispatcher's documented registry seam)
# ---------------------------------------------------------------------------
_CALLS = {"n": 0}
_SPEC = {"args": {"document_id": str}, "required": ("document_id",)}


def _flaky_get(document_id: str) -> dict:
    """Timeout on the FIRST call, then behave like the real tool."""
    _CALLS["n"] += 1
    if _CALLS["n"] == 1:
        raise TimeoutError("controlled transient timeout (test)")
    return tools.get_document(document_id)


def _dead_get(document_id: str) -> dict:
    """Timeout on EVERY call (controlled permanent failure)."""
    _CALLS["n"] += 1
    raise TimeoutError("controlled permanent timeout (test)")


def _swap_get_document(func):
    """Context helper: put `func` in the registry, restore in finally."""
    class _Guard:
        def __enter__(self):
            self._real = tools.TOOL_REGISTRY["get_document"]
            tools.TOOL_REGISTRY["get_document"] = {"func": func, "spec": _SPEC}
            _CALLS["n"] = 0
            return self

        def __exit__(self, *exc):
            tools.TOOL_REGISTRY["get_document"] = self._real
            return False
    return _Guard()


class Day04TestBase(unittest.TestCase):
    """Shared setup: dispatcher instrumentation starts empty every test."""

    def setUp(self):
        reset_dispatcher_logs()


# ===========================================================================
# D04-T01 - state isolation
# ===========================================================================
class Day04StateTests(Day04TestBase):

    def test_initial_state_has_required_core_fields(self):
        state = initial_state("dev-clean-001", "req-t01")
        for key in ("request_id", "document_id", "record", "missing",
                    "issues", "observations", "status", "step_count",
                    "emergency_stop"):
            self.assertIn(key, state)
        self.assertEqual(state["status"], "new")
        self.assertEqual(state["step_count"], 0)
        self.assertIsNone(state["record"])
        self.assertFalse(state["emergency_stop"])
        # budget/loop fields filled for new runs (T05/T07)
        self.assertEqual(state["attempts_by_tool"], {})
        self.assertEqual(state["max_steps"], 20)
        self.assertIsNone(state["deadline_seconds"])
        self.assertEqual(state["policy_evidence"], [])
        self.assertEqual(state["searches_done"], 0)

    def test_initial_state_is_fresh_per_call(self):
        a = initial_state("dev-clean-001", "req-a")
        b = initial_state("dev-clean-001", "req-b")
        for key in ("missing", "issues", "observations", "attempts_by_tool",
                    "policy_evidence"):
            self.assertIsNot(a[key], b[key], f"{key} shared between states")
        a["missing"].append("currency")
        a["attempts_by_tool"]["get_document"] = 9
        self.assertEqual(b["missing"], [])
        self.assertEqual(b["attempts_by_tool"], {})

    def test_nodes_return_partial_updates_without_mutating_input(self):
        state = initial_state("dev-clean-001", "req-t01-node")
        update = graph.load_node(state)
        # input untouched
        self.assertEqual(state["observations"], [])
        self.assertIsNone(state["record"])
        self.assertEqual(state["step_count"], 0)
        # update is a partial dict, not a full state
        self.assertIn("record", update)
        self.assertNotIn("request_id", update)
        self.assertEqual(update["step_count"], 1)

    def test_run_plain_does_not_mutate_input_state(self):
        state = initial_state("dev-clean-001", "req-t01-run")
        final = run_plain(state)
        self.assertEqual(state["step_count"], 0)
        self.assertEqual(state["status"], "new")
        self.assertEqual(state["observations"], [])
        self.assertEqual(final["status"], "proposed")
        self.assertEqual(final["step_count"], 4)


# ===========================================================================
# D04-T03 - routing priorities + the T08 kept regression
# ===========================================================================
class Day04RoutingTests(Day04TestBase):

    def test_routes_map_is_exactly_the_four_business_statuses(self):
        # D09-T05 contract evolution (documented in
        # evidence/day09/fix_hypothesis.txt): the workflow's review gate
        # added needs_review as a fourth business status, routed to the
        # existing finish node (human packet, approved=False). The Day 4
        # three-status assertion is EXTENDED, not weakened: it still pins
        # the exact map, and every original mapping assertion below is
        # unchanged. Before Day 9 the graph could never route a document
        # to a human reviewer for suspicious text / above-threshold
        # amounts, which the evaluation contract requires.
        self.assertEqual(graph.ROUTES, {
            "blocked": "finish",
            "needs_info": "request_info",
            "proposed": "proposal",
            "needs_review": "finish",
        })
        self.assertEqual(route_after_decide("blocked"), "finish")
        self.assertEqual(route_after_decide("needs_info"), "request_info")
        self.assertEqual(route_after_decide("proposed"), "proposal")
        self.assertEqual(route_after_decide("needs_review"), "finish")

    def test_route_after_decide_rejects_unknown_including_approved(self):
        for bad in ("approved", "proposal", "new", "", None):
            with self.assertRaises(ValueError, msg=f"route({bad!r})"):
                route_after_decide(bad)

    def test_decide_priority_emergency_beats_issues_beats_missing(self):
        base = initial_state("dev-clean-001", "req-priority")
        # clean -> proposed
        self.assertEqual(graph.decide_node(base)["status"], "proposed")
        # missing only -> needs_info
        self.assertEqual(graph.decide_node(
            {**base, "missing": ["currency"]})["status"], "needs_info")
        # issues beat missing -> blocked
        self.assertEqual(graph.decide_node(
            {**base, "missing": ["currency"],
             "issues": ["total_mismatch: x"]})["status"], "blocked")
        # emergency beats everything -> blocked
        self.assertEqual(graph.decide_node(
            {**base, "emergency_stop": True, "missing": ["currency"],
             "issues": ["total_mismatch: x"]})["status"], "blocked")

    def test_missing_fields_route_to_request_info(self):
        """KEPT REGRESSION (D04-T08 controlled failure).

        The injected bug routed ROUTES["needs_info"] to "finish", so a
        document missing its currency received a review packet instead of
        a question. The assertion below is exactly the one that failed;
        the smallest fix was restoring that ONE dict entry.
        """
        final = run_plain(initial_state("dev-missing-currency-003",
                                        "req-t08-regression"),
                          trace=True)
        self.assertEqual(graph.ROUTES["needs_info"], "request_info")
        self.assertEqual(final["status"], "needs_info")
        # the terminal node actually executed must be request_info_node
        self.assertEqual(final["trace_log"][-1]["node"], "request_info_node")
        self.assertEqual(route_after_decide(final["status"]), "request_info")
        # the question names exactly the missing field
        self.assertEqual(final["question"]["missing_fields"], ["currency"])
        self.assertIn("currency", final["question"]["question"])

    def test_mixed_case_blocked_with_both_reasons(self):
        """Missing field AND hard issue: blocked, nothing erased (T03)."""
        mixed_text = (
            "Vendor: Demo Supplies\n"
            "Invoice: INV-MIX-001\n"
            "Item: Folder | 3 | 20.00\n"
            "Tax: 0.00\n"
            "Total: 99.99"          # computed would be 60.00 -> mismatch
        )
        extracted = extract_training_text(mixed_text, "controlled-mixed-001")
        state = initial_state("controlled-mixed-001", "req-t04-mixed")
        state["record"] = {
            "document_id": "controlled-mixed-001",
            "fields": extracted["fields"],
            "source_text": extracted["source_text"],
            "raw_values": extracted["raw_values"],
            "spans": extracted["spans"],
            "evidence": extracted["evidence"],
            "extraction_issues": extracted["issues"],
            "source": {"file": "controlled-test-input (not a fixture)"},
            "policy_id": None, "split": "controlled",
            "tool_call_id": "controlled-load-1",
        }
        final = run_plain(state)          # load skipped: record given
        self.assertEqual(final["status"], "blocked")
        self.assertEqual(route_after_decide(final["status"]), "finish")
        # BOTH reasons preserved - blocking never erases the missing list
        self.assertEqual(final["missing"], ["currency"])
        self.assertTrue(any(i.startswith("total_mismatch")
                            for i in final["issues"]))
        self.assertEqual(final["review"]["missing_fields"], ["currency"])
        self.assertTrue(any(i.startswith("total_mismatch")
                            for i in final["review"]["hard_issues"]))
        self.assertFalse(final["review"]["approved"])


# ===========================================================================
# D04-T02/T08 - plain runner outcomes on controlled cases
# ===========================================================================
class Day04PlainRunnerTests(Day04TestBase):

    def test_clean_document_reaches_proposal(self):
        final = run_plain(initial_state("dev-clean-001", "req-plain-clean"))
        self.assertEqual(final["status"], "proposed")
        self.assertEqual(route_after_decide(final["status"]), "proposal")
        self.assertEqual(final["step_count"], 4)
        self.assertFalse(final["proposal"]["approved"])
        self.assertEqual(final["attempts_by_tool"], {"get_document": 1})

    def test_unknown_document_blocked_without_keyerror(self):
        final = run_plain(initial_state("dev-clean-999", "req-plain-999"))
        self.assertEqual(final["status"], "blocked")
        self.assertIn("document_not_found: not_found", final["issues"])
        self.assertFalse(final["review"]["approved"])

    def test_timeout_issue_labelled_load_failed_not_not_found(self):
        """D04-T08 honesty fix: a timeout is NOT 'document not found'."""
        with _swap_get_document(_dead_get):
            final = run_plain(initial_state("dev-clean-001", "req-plain-timeout"))
        self.assertEqual(final["status"], "blocked")
        self.assertIn("load_failed: timeout", final["issues"])
        self.assertFalse(any(i.startswith("document_not_found")
                             for i in final["issues"]))
        # budget respected: exactly the default 3 attempts
        self.assertEqual(final["attempts_by_tool"], {"get_document": 3})
        self.assertEqual(len(tools.EXECUTION_LOG), 3)

    def test_emergency_stop_dispatches_zero_calls(self):
        state = initial_state("dev-clean-001", "req-plain-emergency")
        state["emergency_stop"] = True
        final = run_plain(state)
        self.assertEqual(final["status"], "blocked")
        self.assertEqual(len(tools.EXECUTION_LOG), 0)
        self.assertEqual(final["attempts_by_tool"], {})
        self.assertEqual(final["step_count"], 4)


# ===========================================================================
# D04-T05 - retry, step and time budgets
# ===========================================================================
class Day04BudgetTests(Day04TestBase):

    def test_flaky_tool_recovers_within_budget(self):
        state = initial_state("dev-clean-001", "req-budget-flaky")
        with _swap_get_document(_flaky_get):
            update, envelope, stop = call_with_budget(
                state, "get_document",
                {"document_id": "dev-clean-001"},
                max_attempts=2, call_id="req-budget-flaky-load")
        self.assertEqual(envelope["status"], "ok")
        self.assertIsNone(stop)
        self.assertEqual(update["attempts_by_tool"], {"get_document": 2})
        self.assertEqual(len(tools.EXECUTION_LOG), 2)
        # input state untouched (isolation)
        self.assertEqual(state["attempts_by_tool"], {})

    def test_permanent_timeout_stops_at_budget(self):
        state = initial_state("dev-clean-001", "req-budget-dead")
        with _swap_get_document(_dead_get):
            update, envelope, stop = call_with_budget(
                state, "get_document",
                {"document_id": "dev-clean-001"},
                max_attempts=2, call_id="req-budget-dead-load")
        self.assertEqual(envelope["error_code"], "timeout")
        self.assertTrue(envelope["retryable"])
        self.assertEqual(stop, "retry_budget_exhausted")
        self.assertEqual(update["attempts_by_tool"], {"get_document": 2})
        self.assertEqual(len(tools.EXECUTION_LOG), 2)   # no 3rd dispatch

    def test_invalid_arguments_not_retried(self):
        state = initial_state("dev-clean-001", "req-budget-badargs")
        before_exec = len(tools.EXECUTION_LOG)
        before_rej = len(tools.REJECTION_LOG)
        update, envelope, stop = call_with_budget(
            state, "get_document", {},          # document_id missing
            max_attempts=2, call_id="req-budget-bad")
        self.assertEqual(envelope["error_code"], "invalid_arguments")
        self.assertFalse(envelope["retryable"])
        self.assertEqual(stop, "not_retryable")
        self.assertEqual(update["attempts_by_tool"], {"get_document": 1})
        # rejected BEFORE invocation: zero new executions, one rejection
        self.assertEqual(len(tools.EXECUTION_LOG), before_exec)
        self.assertEqual(len(tools.REJECTION_LOG), before_rej + 1)

    def test_spent_budget_dispatches_nothing_on_reentry(self):
        state = initial_state("dev-clean-001", "req-budget-reentry")
        with _swap_get_document(_dead_get):
            first_update, _, first_stop = call_with_budget(
                state, "get_document",
                {"document_id": "dev-clean-001"},
                max_attempts=2, call_id="req-budget-reentry-load")
            self.assertEqual(first_stop, "retry_budget_exhausted")
            carried = {**state, **first_update}
            execs_before = len(tools.EXECUTION_LOG)
            update, envelope, stop = call_with_budget(
                carried, "get_document",
                {"document_id": "dev-clean-001"},
                max_attempts=2, call_id="req-budget-reentry-load")
        # counter NOT reset: still 2, and nothing new dispatched
        self.assertEqual(update["attempts_by_tool"], {"get_document": 2})
        self.assertIsNone(envelope)
        self.assertEqual(stop, "retry_budget_exhausted")
        self.assertEqual(len(tools.EXECUTION_LOG), execs_before)

    def test_expired_deadline_blocks_before_any_call(self):
        state = initial_state("dev-clean-001", "req-budget-deadline")
        state["deadline_seconds"] = 0.0
        final = run_plain(state)
        self.assertEqual(final["status"], "blocked")
        self.assertEqual(final["step_count"], 0)
        self.assertEqual(final["attempts_by_tool"], {})
        self.assertEqual(len(tools.EXECUTION_LOG), 0)
        self.assertTrue(any(o["kind"] == "budget_event"
                            and o["budget"] == "time"
                            for o in final["observations"]))

    def test_live_deadline_does_not_block_normal_run(self):
        state = initial_state("dev-clean-001", "req-budget-live")
        state["deadline_seconds"] = 30.0
        final = run_plain(state)
        self.assertEqual(final["status"], "proposed")
        self.assertIsNotNone(final["started_monotonic"])

    def test_max_steps_stops_run_at_exact_count(self):
        state = initial_state("dev-clean-001", "req-budget-steps")
        state["max_steps"] = 2
        final = run_plain(state)
        self.assertEqual(final["status"], "blocked")
        self.assertEqual(final["step_count"], 2)
        self.assertIn("step_budget", final["observations"][-1]["detail"])


# ===========================================================================
# D04-T06 - snapshot + thread isolation
# ===========================================================================
class Day04SnapshotTests(Day04TestBase):

    def test_snapshot_is_json_serializable_and_deep_copied(self):
        final = run_plain(initial_state("dev-clean-001", "req-snap"))
        snap = snapshot_state(final)
        text = json.dumps(snap, ensure_ascii=False)   # must not raise
        self.assertIn("docpilot_state_v1", text)
        self.assertEqual(snap["snapshot_kind"], "docpilot_state_v1")
        self.assertEqual(snap["status"], "proposed")
        self.assertEqual(snap["step_count"], 4)
        self.assertEqual(snap["attempts_by_tool"], {"get_document": 1})
        self.assertIsNot(snap["observations"], final["observations"])
        # mutating the live state after snapshotting changes nothing
        final["observations"].append({"kind": "post_snapshot"})
        final["missing"].append("tampered")
        self.assertEqual(snap["missing"], [])
        self.assertEqual(len(snap["observations"]), 5)

    def test_snapshot_excludes_process_local_fields(self):
        state = initial_state("dev-clean-001", "req-snap-local")
        state["deadline_seconds"] = 30.0
        final = run_plain(state, trace=True)      # arms clock + trace log
        self.assertIsNotNone(final["started_monotonic"])
        snap = snapshot_state(final)
        self.assertNotIn("started_monotonic", snap)   # process-local clock
        self.assertNotIn("trace_log", snap)           # test-only debug


@unittest.skipUnless(graph_framework is not None, "langgraph not installed")
class Day04ThreadIsolationTests(Day04TestBase):
    """D04-T06: InMemorySaver keeps two learners' runs separate."""

    def test_thread_isolation_two_learners(self):
        from langgraph.checkpoint.memory import InMemorySaver

        checkpointer = InMemorySaver()
        compiled = graph_framework.build_graph(checkpointer=checkpointer)
        cfg_a = {"configurable": {"thread_id": "learner-A"}}
        cfg_b = {"configurable": {"thread_id": "learner-B"}}

        result_a = compiled.invoke(
            initial_state("dev-clean-001", "req-thread-a"), config=cfg_a)
        state_a = compiled.get_state(cfg_a)
        result_b = compiled.invoke(
            initial_state("dev-missing-currency-003", "req-thread-b"),
            config=cfg_b)
        state_b = compiled.get_state(cfg_b)

        # different documents, different outcomes per thread
        self.assertEqual(state_a.values["document_id"], "dev-clean-001")
        self.assertEqual(state_b.values["document_id"],
                         "dev-missing-currency-003")
        self.assertEqual(state_a.values["status"], "proposed")
        self.assertEqual(state_b.values["status"], "needs_info")
        self.assertEqual(result_a["document_id"], "dev-clean-001")
        self.assertEqual(result_b["document_id"], "dev-missing-currency-003")

        # tool observations never see the other thread's document
        docs_a = {o.get("data", {}).get("document_id")
                  for o in state_a.values["observations"]
                  if o["kind"] == "tool_observation"}
        docs_b = {o.get("data", {}).get("document_id")
                  for o in state_b.values["observations"]
                  if o["kind"] == "tool_observation"}
        self.assertEqual(docs_a, {"dev-clean-001"})
        self.assertEqual(docs_b, {"dev-missing-currency-003"})

        # request ids never cross threads
        reqs_a = {o.get("request_id")
                  for o in state_a.values["observations"]}
        reqs_b = {o.get("request_id")
                  for o in state_b.values["observations"]}
        self.assertNotIn("req-thread-b", reqs_a)
        self.assertNotIn("req-thread-a", reqs_b)

        # document-specific detail stays with its thread
        self.assertEqual(state_a.values["missing"], [])
        self.assertEqual(state_b.values["missing"], ["currency"])

        # both runs completed (nothing half-applied) and are on record
        self.assertEqual(state_a.next, ())
        self.assertEqual(state_b.next, ())
        threads = {s.config["configurable"]["thread_id"]
                   for s in checkpointer.list(None)}
        self.assertEqual(threads, {"learner-A", "learner-B"})


# ===========================================================================
# D04-T07 - bounded ReAct-style loop (SCRIPTED, not a live model)
# ===========================================================================
class Day04ReActTests(Day04TestBase):

    def test_selector_output_contract_rejects_violations(self):
        violations = [
            {"action": "approve_payment", "reason": "evidence_ready"},
            {"action": "search_policy"},
            {"action": "search_policy", "reason": "because I thought ..."},
            {"action": "search_policy", "reason": "ok", "thoughts": "hidden"},
        ]
        for bad in violations:
            with self.assertRaises(ValueError, msg=str(bad)):
                validate_selector_output(bad)
        good = validate_selector_output(
            {"action": "finish_proposal", "reason": "evidence_ready"})
        self.assertEqual(good, {"action": "finish_proposal",
                                "reason": "evidence_ready"})
        # the loop may only ever take these three actions
        self.assertEqual(REACT_ACTIONS,
                         ("search_policy", "request_missing_info",
                          "finish_proposal"))

    def test_policy_evidence_changes_decision(self):
        result = run_react(initial_state("dev-clean-001", "req-react-clean"),
                           max_searches=3, query="approval threshold")
        self.assertEqual(result["exit"], "finished")
        self.assertEqual(result["stop_reason"], "proposal_ready")
        actions = [d["action"] for d in result["decisions"]]
        self.assertEqual(actions[0], "search_policy")
        self.assertIn("finish_proposal", actions[1:])
        state = result["state"]
        self.assertGreater(len(state["policy_evidence"]), 0)
        self.assertEqual(state["status"], "proposed")
        self.assertFalse(state["proposal"]["approved"])
        # causal check: evidence - not iteration count - flips the decision
        without = dict(state)
        without["policy_evidence"] = []
        self.assertEqual(scripted_select(without)["action"], "search_policy")
        self.assertNotEqual(scripted_select(state)["action"], "search_policy")

    def test_empty_searches_stop_at_budget(self):
        before = len(tools.EXECUTION_LOG)
        result = run_react(initial_state("dev-clean-001", "req-react-empty"),
                           max_searches=2,
                           query="totally-unrelated-zzz")
        searches = [e for e in tools.EXECUTION_LOG[before:]
                    if e["name"] == "lookup_policy"]
        self.assertEqual(result["exit"], "stopped_for_review")
        self.assertEqual(result["stop_reason"],
                         "policy_search_budget_exhausted")
        self.assertEqual(result["state"]["searches_done"], 2)
        self.assertEqual(result["state"]["policy_evidence"], [])
        self.assertEqual(len(searches), 2)      # exactly max_searches
        self.assertTrue(any(o["kind"] == "budget_event"
                            for o in result["state"]["observations"]))

    def test_missing_fields_exit_stops_for_review(self):
        result = run_react(
            initial_state("dev-missing-currency-003", "req-react-miss"),
            max_searches=2, query="approval threshold")
        self.assertEqual(result["exit"], "stopped_for_review")
        self.assertEqual(result["stop_reason"], "awaiting_missing_fields")
        self.assertEqual(result["state"]["status"], "needs_info")
        self.assertEqual(result["state"]["question"]["missing_fields"],
                         ["currency"])

    def test_hard_issue_exit_without_policy_search(self):
        result = run_react(
            initial_state("dev-bad-total-002", "req-react-bad"),
            max_searches=2, query="approval threshold")
        # blocked document: selector goes straight to finish, no search
        self.assertEqual(result["decisions"][0],
                         {"action": "finish_proposal",
                          "reason": "hard_blocked"})
        self.assertEqual(result["exit"], "stopped_for_review")
        self.assertEqual(result["state"]["status"], "blocked")
        self.assertFalse(result["state"]["review"]["approved"])

    def test_loop_budgets_bound_the_loop(self):
        # step budget: decide ran (step 3) but the terminal node is refused
        s1 = initial_state("dev-clean-001", "req-react-steps")
        s1["max_steps"] = 3
        r1 = run_react(s1, max_searches=5, query="approval threshold")
        self.assertEqual(r1["exit"], "stopped_for_review")
        self.assertEqual(r1["stop_reason"], "step_budget_exhausted")
        self.assertEqual(r1["state"]["step_count"], 3)
        # deadline: stopped before any node ran
        s2 = initial_state("dev-clean-001", "req-react-deadline")
        s2["deadline_seconds"] = 0.0
        r2 = run_react(s2, max_searches=5, query="approval threshold")
        self.assertEqual(r2["stop_reason"], "deadline_exceeded")
        self.assertEqual(r2["state"]["step_count"], 0)
        # every search attempt is on the T05 counter record
        self.assertEqual(r1["state"]["attempts_by_tool"].get(
            "lookup_policy"), 1)

    def test_future_model_selector_contract_shape(self):
        final = run_plain(initial_state("dev-clean-001", "req-react-contract"))
        contract = model_selector_contract(final, max_searches=3)
        self.assertEqual(sorted(contract),
                         ["allowed_actions", "budget",
                          "current_observations", "schema"])
        self.assertEqual(contract["allowed_actions"], list(REACT_ACTIONS))
        self.assertGreaterEqual(contract["budget"]["searches_left"], 0)
        self.assertGreaterEqual(contract["budget"]["steps_left"], 0)
        # the scripted selector's output passes its own contract
        out = validate_selector_output(scripted_select(final))
        self.assertIn(out["action"], contract["allowed_actions"])
        self.assertEqual(set(out), {"action", "reason"})


# ===========================================================================
# D04-T08 - six-case transition table + LangGraph parity
# ===========================================================================
class _DummyGuard:
    """No-op context manager for cases that need no registry swap."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Day04TransitionTableTests(Day04TestBase):

    def test_six_case_transition_table(self):
        cases = [
            # (label, doc, override, route, status, executions)
            ("1 clean", "dev-clean-001", None, "proposal", "proposed", 1),
            ("2 missing", "dev-missing-currency-003", None,
             "request_info", "needs_info", 1),
            ("3 hard issue", "dev-bad-total-002", None,
             "finish", "blocked", 1),
            ("5 flaky timeout", "dev-clean-001", _flaky_get,
             "proposal", "proposed", 2),
            ("6 permanent timeout", "dev-clean-001", _dead_get,
             "finish", "blocked", 3),
        ]
        for label, doc, override, want_route, want_status, want_execs in cases:
            with self.subTest(case=label):
                reset_dispatcher_logs()
                _CALLS["n"] = 0
                ctx = (_swap_get_document(override) if override
                       else _DummyGuard())
                with ctx:
                    final = run_plain(initial_state(doc, f"req-t08-{label}"),
                                      trace=True)
                self.assertEqual(route_after_decide(final["status"]),
                                 want_route)
                self.assertEqual(final["status"], want_status)
                self.assertEqual(final["trace_log"][-1]["node"],
                                 want_route + "_node")
                self.assertEqual(len(tools.EXECUTION_LOG), want_execs)

        # emergency stop is its own row: 0 calls, finish/blocked
        reset_dispatcher_logs()
        state = initial_state("dev-clean-001", "req-t08-emergency")
        state["emergency_stop"] = True
        final = run_plain(state, trace=True)
        self.assertEqual(route_after_decide(final["status"]), "finish")
        self.assertEqual(final["trace_log"][-1]["node"], "finish_node")
        self.assertEqual(len(tools.EXECUTION_LOG), 0)

    def test_six_case_case6_carries_honest_failure_label(self):
        with _swap_get_document(_dead_get):
            final = run_plain(initial_state("dev-clean-001", "req-t08-c6"))
        self.assertIn("load_failed: timeout", final["issues"])
        self.assertEqual(final["attempts_by_tool"], {"get_document": 3})
        budget = [o for o in final["observations"]
                  if o["kind"] == "budget_event"]
        self.assertTrue(budget)


@unittest.skipUnless(graph_framework is not None, "langgraph not installed")
class Day04FrameworkParityTests(Day04TestBase):
    """D04-T04/T08: the compiled StateGraph agrees with run_plain."""

    def test_framework_matches_plain_on_both_fixtures(self):
        for doc in ("dev-clean-001", "dev-missing-currency-003"):
            with self.subTest(document=doc):
                result = graph_framework._compare(doc)
                self.assertTrue(result["match"],
                                f"framework diverged: {result}")

    def test_framework_route_returns_status_label(self):
        # LangGraph hands the decide OUTPUT dict to the path function
        self.assertEqual(graph_framework.framework_route(
            {"status": "proposed"}), "proposed")
        self.assertEqual(graph_framework.framework_route(
            {"status": "needs_info"}), "needs_info")
        # and the endpoints map is the SAME ROUTES the plain runner uses
        self.assertIs(graph_framework.ROUTES, graph.ROUTES)


if __name__ == "__main__":
    unittest.main()
