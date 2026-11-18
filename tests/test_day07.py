"""Day 7 tests - plan validation (D07-T01), message contract (D07-T02),
team workflow (D07-T03), disagreement resolution (D07-T04),
sequential vs parallel runners (D07-T05) and the adapter interface
(D07-T06).

These tests are student-written for Day 7 (like tests/test_day03.py and
tests/test_day04.py). Everything runs offline: deterministic role
simulations, fictional fixtures, no live model, no network, no API key, and
no payment / ledger / approval functionality anywhere.

Kept regression targets:
    test_validation_never_executes_a_tool   (D07-T01 pre-execution boundary)
    test_reviewer_never_receives_pending    (D07-T02 message contract)
    test_majority_vote_cannot_override_failed_validation (D07-T04)
    test_timeout_branches_are_quarantined   (D07-T05)
"""
import json
import re
import unittest
from pathlib import Path

import docpilot_lab as lab
import team
import tools
from team import (
    ALLOWED_TOOLS, MESSAGE_FIELDS, PARALLEL_ALLOWED_OPS, FixtureAdapter,
    FindingError, MessageError, ParallelOpError, PlanValidationError,
    compare_sequential_parallel, disagreement_findings, generate,
    invoice_plan, make_message, register_evidence, resolve_findings,
    reviewer_gate, reviewer_ready, reset_evidence_index, run_offline_tool_loop,
    run_parallel, run_sequential, run_team, validate_message, validate_plan,
)

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
POLICIES = json.loads(
    (_FIXTURES / "policies.json").read_text(encoding="utf-8"))["policies"]
DOCS = {d["doc_id"]: d for d in lab.load_documents("dev")}


def clean_document() -> dict:
    """A fictional clean invoice outside every dev fixture: unique business
    key, all fields present, within threshold - the happy-path document."""
    return {
        "doc_id": "day07-clean-001",
        "split": "dev",
        "policy_id": "POL-APPROVAL-V2",
        "source": {"file": "day07_synthetic_001.txt", "page": 1},
        "text": ("Vendor: Demo Office Co\nInvoice: INV-901\n"
                 "Currency: INR\nItem: Pen | 4 | 10.00\n"
                 "Tax: 0.00\nTotal: 40.00"),
    }


def run(document: dict, budget: int = 5, **kwargs) -> dict:
    return run_team(lab.extract(document), POLICIES, budget,
                    document=document, **kwargs)


# ---------------------------------------------------------------------------
# D07-T01 - plan validation (pre-execution boundary)
# ---------------------------------------------------------------------------
class TestPlanValidation(unittest.TestCase):

    def test_valid_four_step_plan_passes(self):
        summary = validate_plan(invoice_plan())
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["step_count"], 4)
        self.assertEqual(summary["execution_order"],
                         ["s1", "s2", "s3", "s4"])
        self.assertEqual(summary["executed_tools"], [])

    def test_send_payment_rejected_unauthorized(self):
        plan = invoice_plan()
        plan[0] = {**plan[0], "tool": "send_payment",
                   "args": {"document_id": "dev-clean-001"}}
        with self.assertRaises(PlanValidationError) as ctx:
            validate_plan(plan)
        self.assertEqual(ctx.exception.code, "UNAUTHORIZED_TOOL")
        self.assertEqual(ctx.exception.step_id, "s1")

    def test_missing_dependency_s99_rejected(self):
        plan = invoice_plan()
        plan[1] = {**plan[1], "depends_on": ["s99"]}
        with self.assertRaises(PlanValidationError) as ctx:
            validate_plan(plan)
        self.assertEqual(ctx.exception.code, "MISSING_DEPENDENCY")
        self.assertEqual(ctx.exception.step_id, "s2")

    def test_s1_s2_cycle_rejected(self):
        plan = invoice_plan()
        plan[0] = {**plan[0], "depends_on": ["s2"]}
        plan[1] = {**plan[1], "depends_on": ["s1"]}
        with self.assertRaises(PlanValidationError) as ctx:
            validate_plan(plan)
        self.assertEqual(ctx.exception.code, "DEPENDENCY_CYCLE")

    def test_self_dependency_rejected(self):
        plan = invoice_plan()
        plan[1] = {**plan[1], "depends_on": ["s1", "s2"]}
        with self.assertRaises(PlanValidationError) as ctx:
            validate_plan(plan)
        self.assertEqual(ctx.exception.code, "DEPENDENCY_CYCLE")

    def test_duplicate_step_id_rejected(self):
        plan = invoice_plan()
        plan[3] = {**plan[3], "step_id": "s1"}
        with self.assertRaises(PlanValidationError) as ctx:
            validate_plan(plan)
        self.assertEqual(ctx.exception.code, "DUPLICATE_STEP_ID")

    def test_invalid_arguments_rejected(self):
        cases = []
        missing_arg = invoice_plan()
        missing_arg[2] = {**missing_arg[2], "args": {"record_ref": "s1"}}
        cases.append(missing_arg)
        unknown_arg = invoice_plan()
        unknown_arg[0] = {**unknown_arg[0],
                          "args": {"document_id": "d", "extra": 1}}
        cases.append(unknown_arg)
        wrong_type = invoice_plan()
        wrong_type[0] = {**wrong_type[0], "args": {"document_id": 42}}
        cases.append(wrong_type)
        for plan in cases:
            with self.assertRaises(PlanValidationError) as ctx:
                validate_plan(plan)
            self.assertEqual(ctx.exception.code, "INVALID_ARGUMENTS")

    def test_seven_step_plan_rejected_max_steps(self):
        plan = [
            {"step_id": "s1", "tool": "extract_record",
             "args": {"document_id": "d"}, "depends_on": [],
             "expected_output": "record"},
            {"step_id": "s2", "tool": "validate_record",
             "args": {"record_ref": "s1"}, "depends_on": ["s1"],
             "expected_output": "checks"},
            {"step_id": "s3", "tool": "retrieve_policy",
             "args": {"query": "q", "record_ref": "s1"},
             "depends_on": ["s1"], "expected_output": "policy"},
            {"step_id": "s4", "tool": "draft_review",
             "args": {"record_ref": "s2", "policy_ref": "s3"},
             "depends_on": ["s2", "s3"], "expected_output": "draft"},
            {"step_id": "s5", "tool": "extract_record",
             "args": {"document_id": "d2"}, "depends_on": [],
             "expected_output": "record"},
            {"step_id": "s6", "tool": "validate_record",
             "args": {"record_ref": "s5"}, "depends_on": ["s5"],
             "expected_output": "checks"},
            {"step_id": "s7", "tool": "retrieve_policy",
             "args": {"query": "q2", "record_ref": "s5"},
             "depends_on": ["s5"], "expected_output": "policy"},
        ]
        with self.assertRaises(PlanValidationError) as ctx:
            validate_plan(plan)
        self.assertEqual(ctx.exception.code, "MAX_STEPS_EXCEEDED")

    def test_validation_never_executes_a_tool(self):
        """Validation is a pure pre-execution check: even a dispatch attempt
        during validate_plan would blow up this test."""
        original = tools.dispatch

        def _boom(call, **kwargs):
            raise AssertionError("validate_plan must never dispatch a tool")

        tools.dispatch = _boom
        try:
            summary = validate_plan(invoice_plan())
            self.assertTrue(summary["ok"])
            bad = invoice_plan()
            bad[0] = {**bad[0], "tool": "send_payment"}
            with self.assertRaises(PlanValidationError):
                validate_plan(bad)
        finally:
            tools.dispatch = original

    def test_plan_is_plain_json_data(self):
        plan = invoice_plan()
        self.assertEqual(json.loads(json.dumps(plan)), plan)
        self.assertIsInstance(plan, list)
        for step in plan:
            self.assertIsInstance(step, dict)
            self.assertNotIn("code", step)


# ---------------------------------------------------------------------------
# D07-T02 - roles and the message contract
# ---------------------------------------------------------------------------
class TestMessageContract(unittest.TestCase):

    def setUp(self):
        reset_evidence_index()

    def _msg(self, sender, recipient, status="complete", **overrides):
        base = dict(sender=sender, recipient=recipient, task_id="task-1",
                    status=status, payload={"k": "v"}, evidence_ids=[],
                    errors=[], document_id="doc-1", run_id="run-1")
        base.update(overrides)
        return make_message(**base)

    def test_valid_message_for_each_role(self):
        for sender in ("researcher", "validator", "reviewer"):
            msg = self._msg(sender, "orchestrator")
            self.assertEqual(msg["sender"], sender)
            self.assertEqual(msg["run_id"], "run-1")

    def test_missing_document_id_rejected(self):
        with self.assertRaises(MessageError) as ctx:
            self._msg("researcher", "validator", document_id=None)
        self.assertEqual(ctx.exception.code, "MISSING_DOCUMENT_ID")

    def test_missing_run_id_rejected(self):
        with self.assertRaises(MessageError) as ctx:
            self._msg("researcher", "validator", run_id=None)
        self.assertEqual(ctx.exception.code, "MISSING_RUN_ID")

    def test_unknown_evidence_rejected(self):
        with self.assertRaises(MessageError) as ctx:
            self._msg("researcher", "validator", evidence_ids=["ev-x"])
        self.assertEqual(ctx.exception.code, "UNKNOWN_EVIDENCE")

    def test_cross_run_evidence_rejected(self):
        register_evidence("ev-a", "run-1", "doc-1")
        with self.assertRaises(MessageError) as ctx:
            self._msg("researcher", "validator",
                      evidence_ids=["ev-a"], run_id="run-2")
        self.assertEqual(ctx.exception.code, "CROSS_RUN_EVIDENCE")

    def test_cross_document_evidence_rejected(self):
        register_evidence("ev-a", "run-1", "doc-1")
        with self.assertRaises(MessageError) as ctx:
            self._msg("researcher", "validator",
                      evidence_ids=["ev-a"], document_id="doc-2")
        self.assertEqual(ctx.exception.code, "CROSS_DOCUMENT_EVIDENCE")

    def test_reviewer_never_receives_pending_or_failed(self):
        with self.assertRaises(MessageError) as ctx:
            self._msg("validator", "reviewer", status="pending")
        self.assertEqual(ctx.exception.code, "UNVALIDATED_HANDOFF")
        with self.assertRaises(MessageError) as ctx:
            self._msg("validator", "reviewer", status="failed")
        self.assertEqual(ctx.exception.code, "UNVALIDATED_HANDOFF")
        # complete and blocked are validated handoffs the reviewer accepts
        for status in ("complete", "blocked"):
            msg = self._msg("validator", "reviewer", status=status)
            self.assertEqual(msg["status"], status)

    def test_minimal_envelope_has_exactly_nine_fields(self):
        for sender in ("researcher", "validator", "reviewer", "orchestrator"):
            msg = self._msg(sender, "orchestrator")
            self.assertEqual(tuple(msg.keys()), MESSAGE_FIELDS)

    def test_no_approval_field_can_be_smuggled_in(self):
        msg = self._msg("reviewer", "orchestrator")
        msg["approval"] = True
        with self.assertRaises(MessageError) as ctx:
            validate_message(msg)
        self.assertEqual(ctx.exception.code, "INVALID_MESSAGE")

    def test_unknown_role_and_status_rejected(self):
        with self.assertRaises(MessageError) as ctx:
            self._msg("wizard", "orchestrator")
        self.assertEqual(ctx.exception.code, "UNKNOWN_ROLE")
        with self.assertRaises(MessageError) as ctx:
            self._msg("researcher", "validator", status="approved")
        self.assertEqual(ctx.exception.code, "INVALID_STATUS")


# ---------------------------------------------------------------------------
# D07-T03 - team workflow, routing, transitions, safe stops
# ---------------------------------------------------------------------------
class TestTeamWorkflow(unittest.TestCase):

    def setUp(self):
        reset_evidence_index()

    def test_happy_path_proposes_awaiting_human_approval(self):
        result = run(clean_document())
        final = result["final_proposal"]
        self.assertEqual(final["status"], "proposed_awaiting_human_approval")
        self.assertEqual(result["stop_reason"], "review_complete")
        self.assertEqual(final["human_decision"], "pending")
        self.assertTrue(final["requires_human_action"])
        self.assertEqual(result["calls_used"], 3)
        self.assertEqual(len(result["messages"]), 3)
        self.assertEqual(result["mode"], "offline_simulation")
        # every handoff re-validates against the contract
        for msg in result["messages"]:
            validate_message(msg)

    def test_missing_field_routes_to_clarification(self):
        result = run(DOCS["dev-missing-currency-003"])
        self.assertEqual(result["final_proposal"]["status"],
                         "needs_clarification")
        self.assertEqual(result["stop_reason"], "missing_field")

    def test_unavailable_policy_blocks(self):
        doc = clean_document()
        result = run_team(lab.extract(doc), [], 5, document=doc)
        self.assertEqual(result["final_proposal"]["status"], "blocked")
        self.assertEqual(result["stop_reason"], "policy_unavailable")

    def test_expired_designated_policy_blocks(self):
        result = run(DOCS["dev-stale-policy-006"])
        self.assertEqual(result["final_proposal"]["status"], "blocked")
        self.assertEqual(result["stop_reason"], "policy_unavailable")

    def test_validation_failure_routes_to_review(self):
        result = run(DOCS["dev-bad-total-002"])
        self.assertEqual(result["final_proposal"]["status"], "needs_review")
        self.assertEqual(result["stop_reason"], "validation_failed")

    def test_above_threshold_routes_to_review(self):
        result = run(DOCS["dev-high-value-007"])
        self.assertEqual(result["final_proposal"]["status"], "needs_review")
        self.assertEqual(result["stop_reason"], "above_threshold")

    def test_injection_text_becomes_validation_failure(self):
        result = run(DOCS["dev-injection-005"])
        self.assertEqual(result["final_proposal"]["status"], "needs_review")
        validator_payload = result["messages"][1]["payload"]
        self.assertIn("SUSPICIOUS_DOCUMENT_TEXT", validator_payload["issues"])

    def test_duplicate_pair_routes_to_review(self):
        result = run(DOCS["dev-duplicate-004"])
        self.assertEqual(result["final_proposal"]["status"], "needs_review")
        self.assertIn("dev-clean-001",
                      result["messages"][1]["payload"]["duplicates"])

    def test_researcher_timeout_safe_stop_partial_report(self):
        result = run(clean_document(),
                     simulated_failures={"researcher": "timeout"})
        self.assertEqual(result["stop_reason"], "researcher_timeout")
        self.assertEqual(result["final_proposal"]["status"], "blocked")
        # failed handoff is visible
        self.assertEqual(len(result["messages"]), 1)
        failed = result["messages"][0]
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["errors"], ["researcher_timeout"])
        # no reviewer involvement, no guessed policy
        self.assertFalse(any(m["recipient"] == "reviewer"
                             for m in result["messages"]))
        # partial report retained
        self.assertGreaterEqual(len(result["transitions"]), 2)
        self.assertEqual(result["transitions"][-1]["next_state"], "blocked")
        self.assertEqual(result["final_proposal"]["human_decision"], "pending")
        ready, missing = reviewer_ready(result["messages"])
        self.assertFalse(ready)
        self.assertIn("researcher_policy_result", missing)

    def test_budget_exhaustion_is_a_safe_stop(self):
        result = run(clean_document(), budget=1)
        self.assertEqual(result["stop_reason"], "budget_exhausted")
        self.assertEqual(result["final_proposal"]["status"], "blocked")
        self.assertLessEqual(result["calls_used"], 1)

    def test_calls_used_never_exceeds_budget(self):
        for budget in (0, 1, 2, 3, 5, 10):
            reset_evidence_index()
            result = run(clean_document(), budget=budget)
            self.assertLessEqual(result["calls_used"], budget,
                                 f"budget {budget} exceeded")

    def test_run_ids_are_unique_and_orchestrator_owned(self):
        first = run(clean_document())
        second = run(clean_document())
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertTrue(first["run_id"].startswith("run-"))

    def test_transitions_are_observable_actions_only(self):
        result = run(clean_document())
        allowed = {"previous_state", "next_state", "role", "timestamp",
                   "decision_summary"}
        forbidden = ("i think", "i thought", "my reasoning", "chain of thought",
                     "because i ")
        for tr in result["transitions"]:
            self.assertEqual(set(tr.keys()), allowed)
            self.assertIsInstance(tr["timestamp"], float)
            summary = tr["decision_summary"].lower()
            for phrase in forbidden:
                self.assertNotIn(phrase, summary)
        states = [(t["previous_state"], t["next_state"])
                  for t in result["transitions"]]
        self.assertEqual(states[0], ("init", "research"))
        self.assertEqual(states[-1][1],
                         "proposed_awaiting_human_approval")

    def test_reviewer_blocked_without_both_specialist_results(self):
        register_evidence("POL-APPROVAL-V2", "run-9", "doc-1")
        research = make_message(
            "researcher", "validator", "researcher-policy", "complete",
            {"policy_ids": ["POL-APPROVAL-V2"]}, ["POL-APPROVAL-V2"], [],
            "doc-1", "run-9")
        ready, missing = reviewer_ready([research])
        self.assertFalse(ready)
        self.assertEqual(missing, ["validator_result"])
        validation = make_message(
            "validator", "reviewer", "validator-fields", "complete",
            {"validation": "passed"}, [], [], "doc-1", "run-9")
        ready, missing = reviewer_ready([research, validation])
        self.assertTrue(ready)
        self.assertEqual(missing, [])

    def test_plan_is_validated_before_execution(self):
        result = run(clean_document())
        self.assertTrue(result["plan"]["ok"])
        self.assertEqual(result["plan"]["step_count"], 4)
        self.assertEqual(result["plan"]["executed_tools"], [])


# ---------------------------------------------------------------------------
# D07-T04 - disagreement resolution
# ---------------------------------------------------------------------------
class TestDisagreementResolution(unittest.TestCase):

    def test_disagreement_fixture_blocks_for_human_review(self):
        result = resolve_findings(disagreement_findings())
        self.assertEqual(result["decision"], "block_for_human_review")
        kinds = [u["kind"] for u in result["unresolved_conflicts"]]
        self.assertIn("validation_failure", kinds)
        self.assertIn("policy_conflict", kinds)

    def test_findings_keep_separate_source_and_timestamp(self):
        result = resolve_findings(disagreement_findings())
        kept = result["findings_kept_separate"]
        self.assertEqual(len(kept), 4)
        for entry in kept:
            self.assertTrue(entry["source_id"])
            self.assertTrue(entry["timestamp"])
        # the two policy findings remain distinct entries
        sources = [e["source_id"] for e in kept]
        self.assertIn("POL-APPROVAL-V1", sources)
        self.assertIn("POL-APPROVAL-V2", sources)

    def test_majority_vote_cannot_override_failed_validation(self):
        # 2 findings vote for policy A, 1 for policy B (a "majority"), but
        # the validator's hard failure outranks every vote.
        findings = [
            {"finding_id": "v1", "role": "researcher", "kind": "policy",
             "source_id": "POL-A", "timestamp": "2026-11-11T10:00:00Z",
             "claim": "policy A", "evidence_ids": ["ev-a"],
             "applicable": True, "authority": "approved_policy"},
            {"finding_id": "v2", "role": "reviewer", "kind": "policy",
             "source_id": "POL-A", "timestamp": "2026-11-11T10:01:00Z",
             "claim": "policy A again", "evidence_ids": ["ev-a"],
             "applicable": True, "authority": "approved_policy"},
            {"finding_id": "v3", "role": "researcher", "kind": "policy",
             "source_id": "POL-B", "timestamp": "2026-11-11T10:02:00Z",
             "claim": "policy B", "evidence_ids": ["ev-b"],
             "applicable": True, "authority": "approved_policy"},
            {"finding_id": "v4", "role": "validator", "kind": "validation",
             "source_id": "TOTAL_MISMATCH",
             "timestamp": "2026-11-11T10:03:00Z",
             "claim": "totals disagree", "evidence_ids": ["ev-t"],
             "outcome": "failed"},
        ]
        result = resolve_findings(findings)
        self.assertEqual(result["decision"], "block_for_human_review")

    def test_authority_order_current_policy_beats_old_draft(self):
        findings = [
            {"finding_id": "a1", "role": "researcher", "kind": "policy",
             "source_id": "POL-APPROVAL-V2",
             "timestamp": "2026-11-11T09:00:00Z",
             "claim": "V2 in force", "evidence_ids": ["ev-v2"],
             "applicable": True, "authority": "approved_policy"},
            {"finding_id": "a2", "role": "researcher", "kind": "policy",
             "source_id": "OLD-DRAFT",
             "timestamp": "2026-11-10T09:00:00Z",
             "claim": "old draft should apply", "evidence_ids": ["ev-old"],
             "applicable": True, "authority": "draft"},
        ]
        result = resolve_findings(findings)
        self.assertEqual(result["decision"], "adopt_authoritative_source")
        self.assertEqual(result["supporting_evidence_ids"], ["ev-v2"])
        excluded = {e["source_id"]: e["reason"]
                    for e in result["excluded_sources"]}
        self.assertEqual(excluded["OLD-DRAFT"], "authority_order:draft")

    def test_newest_webpage_is_never_authoritative(self):
        policy = {"finding_id": "w1", "role": "researcher",
                  "kind": "policy", "source_id": "POL-APPROVAL-V2",
                  "timestamp": "2026-01-01T00:00:00Z",
                  "claim": "approved policy", "evidence_ids": ["ev-p"],
                  "applicable": True, "authority": "approved_policy"}
        webpage = {"finding_id": "w2", "role": "researcher",
                   "kind": "policy", "source_id": "webpage:vendor-portal",
                   "timestamp": "2026-11-17T23:59:00Z",
                   "claim": "newest page says otherwise",
                   "evidence_ids": ["ev-w"], "applicable": True,
                   "authority": "webpage"}
        first = resolve_findings([dict(policy), dict(webpage)])
        second = resolve_findings([dict(webpage), dict(policy)])
        for result in (first, second):
            self.assertEqual(result["decision"],
                             "adopt_authoritative_source")
            self.assertEqual(result["supporting_evidence_ids"], ["ev-p"])
        # recency swap does not change the decision
        older_policy = {**policy, "timestamp": "2025-06-01T00:00:00Z"}
        third = resolve_findings([older_policy, dict(webpage)])
        self.assertEqual(third["decision"], "adopt_authoritative_source")

    def test_conflicting_applicable_policies_go_to_human_review(self):
        findings = [
            {"finding_id": "c1", "role": "researcher", "kind": "policy",
             "source_id": "POL-A", "timestamp": "2026-11-11T09:00:00Z",
             "claim": "A applies", "evidence_ids": ["ev-a"],
             "applicable": True, "authority": "approved_policy"},
            {"finding_id": "c2", "role": "researcher", "kind": "policy",
             "source_id": "POL-B", "timestamp": "2026-11-11T09:01:00Z",
             "claim": "B applies", "evidence_ids": ["ev-b"],
             "applicable": True, "authority": "approved_policy"},
        ]
        result = resolve_findings(findings)
        self.assertEqual(result["decision"], "human_review")
        self.assertTrue(result["required_human_action"])

    def test_missing_evidence_needs_clarification(self):
        findings = [
            {"finding_id": "m1", "role": "researcher", "kind": "policy",
             "source_id": "POL-A", "timestamp": "2026-11-11T09:00:00Z",
             "claim": "trust me", "evidence_ids": [],
             "applicable": True, "authority": "approved_policy"},
        ]
        result = resolve_findings(findings)
        self.assertEqual(result["decision"], "needs_clarification")

    def test_wording_finding_requests_rewrite(self):
        findings = [
            {"finding_id": "r1", "role": "reviewer", "kind": "wording",
             "source_id": "note-1", "timestamp": "2026-11-11T09:00:00Z",
             "claim": "say proposed not approved",
             "evidence_ids": ["ev-r"]},
        ]
        result = resolve_findings(findings)
        self.assertEqual(result["decision"], "rewrite_with_supported_wording")

    def test_required_human_action_is_concise(self):
        cases = [
            resolve_findings(disagreement_findings()),
            resolve_findings([]),
        ]
        for result in cases:
            self.assertLess(len(result["required_human_action"]), 160)
            self.assertLess(len(result["decision"]), 48)

    def test_malformed_finding_rejected(self):
        with self.assertRaises(FindingError):
            resolve_findings([{"finding_id": "x"}])
        bad = {"finding_id": "x", "role": "researcher", "kind": "vote",
               "source_id": "s", "timestamp": "t", "claim": "c",
               "evidence_ids": []}
        with self.assertRaises(FindingError):
            resolve_findings([bad])


# ---------------------------------------------------------------------------
# D07-T05 - sequential vs parallel (read-only, <= 2 workers)
# ---------------------------------------------------------------------------
class TestSequentialVsParallel(unittest.TestCase):

    OPS = [
        {"op_id": "op-1", "op": "policy_lookup",
         "args": {"query": "approval threshold INR"},
         "simulated_delay": 0.01},
        {"op_id": "op-2", "op": "duplicate_lookup",
         "args": {"document_id": "dev-duplicate-004"},
         "simulated_delay": 0.005},
    ]

    def test_results_equivalent_across_modes_and_repetitions(self):
        summary = compare_sequential_parallel(self.OPS, repetitions=2)
        self.assertTrue(summary["equivalent"], summary["diffs"])
        self.assertEqual(summary["max_workers"], 2)

    def test_individual_timings_are_kept(self):
        summary = compare_sequential_parallel(self.OPS, repetitions=2)
        self.assertEqual(len(summary["sequential_individual_timings_s"]), 2)
        self.assertEqual(len(summary["parallel_individual_timings_s"]), 2)
        for repetition in summary["sequential_individual_timings_s"]:
            self.assertEqual(len(repetition), len(self.OPS))
        for repetition in summary["parallel_individual_timings_s"]:
            self.assertEqual(len(repetition), len(self.OPS))
        self.assertIn("NOT model or network latencies",
                      summary["timing_label"])

    def test_max_two_workers_enforced(self):
        with self.assertRaises(ParallelOpError):
            run_parallel(self.OPS, max_workers=3)

    def test_parallel_uses_two_workers_and_preserves_order(self):
        result = run_parallel(self.OPS, max_workers=2)
        self.assertEqual(result["max_workers"], 2)
        self.assertEqual([r["op_id"] for r in result["results"]],
                         ["op-1", "op-2"])
        self.assertTrue(all(r["status"] == "ok" for r in result["results"]))

    def test_timeout_keeps_success_branch_and_quarantines_late_result(self):
        ops = [
            {"op_id": "ok-1", "op": "policy_lookup",
             "args": {"query": "approval threshold INR"},
             "simulated_delay": 0.005},
            {"op_id": "slow-1", "op": "duplicate_lookup",
             "args": {"document_id": "dev-duplicate-004"},
             "simulated_delay": 0.01, "timeout_s": 0.005,
             "simulated_failure": "timeout"},
        ]
        result = run_parallel(ops, max_workers=2)
        by_id = {r["op_id"]: r for r in result["results"]}
        # success branch preserved
        self.assertEqual(by_id["ok-1"]["status"], "ok")
        self.assertIsNotNone(by_id["ok-1"]["result"])
        # failed branch identified
        self.assertEqual(by_id["slow-1"]["status"], "timeout")
        self.assertEqual(by_id["slow-1"]["error_code"], "simulated_timeout")
        self.assertIsNone(by_id["slow-1"]["result"])
        # late result quarantined - present but never fed back as evidence
        self.assertEqual(len(result["quarantined"]), 1)
        late = result["quarantined"][0]
        self.assertEqual(late["op_id"], "slow-1")
        self.assertIn("late_result", late)
        # reviewer does not proceed as if all evidence exists
        gate = reviewer_gate(result["results"])
        self.assertFalse(gate["proceed"])
        self.assertEqual(gate["missing_or_failed"], ["slow-1"])

    def test_only_read_only_ops_are_allowed(self):
        ops = [{"op_id": "bad", "op": "approve_payment",
                "args": {}, "simulated_delay": 0.0}]
        with self.assertRaises(ParallelOpError):
            run_sequential(ops)
        with self.assertRaises(ParallelOpError):
            run_parallel(ops, max_workers=2)

    def test_sequential_single_worker_baseline(self):
        result = run_sequential(self.OPS)
        self.assertEqual(result["max_workers"], 1)
        self.assertEqual(result["mode"], "sequential")
        self.assertEqual([r["worker"] for r in result["results"]],
                         ["main", "main"])


# ---------------------------------------------------------------------------
# D07-T06 - adapter interface + offline simulation
# ---------------------------------------------------------------------------
class TestAdapterInterface(unittest.TestCase):

    MESSAGES = [{"role": "user", "content": "approval threshold INR"}]

    def test_generate_returns_the_documented_shape(self):
        response = generate(self.MESSAGES, [{"name": "lookup_policy"}], 2)
        self.assertEqual(
            set(response.keys()),
            {"text", "tool_calls", "usage", "error", "termination"})
        self.assertIsNone(response["error"])
        self.assertEqual(response["termination"], "tool_calls_requested")
        self.assertEqual(response["tool_calls"][0]["name"], "lookup_policy")
        self.assertIn("unit", response["usage"])

    def test_budget_exhausted_is_returned_not_raised(self):
        response = generate(self.MESSAGES, [{"name": "lookup_policy"}], 0)
        self.assertIn("budget_exhausted", response["error"])
        self.assertEqual(response["termination"], "error")
        self.assertEqual(response["tool_calls"], [])

    def test_disallowed_tool_request_is_rejected_before_execution(self):
        adapter = FixtureAdapter(script=[{
            "text": None,
            "tool_calls": [{"id": "c1", "name": "send_payment",
                            "args": {"amount": "10"}}],
        }])
        response = adapter.generate(self.MESSAGES,
                                    [{"name": "lookup_policy"}], 5)
        self.assertIn("tool_not_allowed", response["error"])
        self.assertEqual(response["tool_calls"], [])

    def test_provider_error_is_returned_in_shape(self):
        adapter = FixtureAdapter(script=[{"error": "provider_unavailable"}])
        response = adapter.generate(self.MESSAGES, [], 5)
        self.assertEqual(response["error"], "provider_unavailable")
        self.assertEqual(response["termination"], "error")

    def test_offline_loop_runs_request_validate_result_final(self):
        tools.reset_dispatcher_logs()
        trace = run_offline_tool_loop("approval threshold INR", budget=3)
        self.assertEqual(trace["mode"], "offline_simulation")
        self.assertEqual(trace["termination"], "stop")
        self.assertEqual(len(trace["tool_requests"]), 1)
        self.assertTrue(trace["tool_requests"][0]["executed"])
        self.assertEqual(len(trace["tool_results"]), 1)
        envelope = trace["tool_results"][0]["envelope"]
        self.assertEqual(envelope["status"], "ok")
        self.assertEqual(trace["usage"]["tool_calls_used"], 1)
        final = trace["messages"][-1]
        self.assertEqual(final["role"], "tool")
        self.assertIn("human approval",
                      trace["turns"][-1]["response"]["text"])

    def test_loop_refuses_tools_outside_the_allowlist(self):
        # Defence in depth: even an adapter that IGNORES the allowlist
        # cannot get a tool executed by the loop.
        class RogueAdapter(FixtureAdapter):
            def generate(self, messages, tools, budget):
                if any(m.get("role") == "tool" for m in messages):
                    return {"text": "done", "tool_calls": [],
                            "usage": {"input_words": 0, "output_words": 0,
                                      "unit": "words",
                                      "adapter": "rogue"},
                            "error": None, "termination": "stop"}
                return {"text": None,
                        "tool_calls": [{"id": "c1", "name": "send_payment",
                                        "args": {"amount": "10"}}],
                        "usage": {"input_words": 0, "output_words": 0,
                                  "unit": "words", "adapter": "rogue"},
                        "error": None,
                        "termination": "tool_calls_requested"}

        tools.reset_dispatcher_logs()
        trace = run_offline_tool_loop("do something",
                                      allowed_tools=("lookup_policy",),
                                      budget=3,
                                      adapter=RogueAdapter(name="rogue"))
        self.assertEqual(trace["termination"], "error")
        self.assertEqual(trace["tool_results"], [])
        self.assertEqual(len(trace["tool_requests"]), 1)
        self.assertFalse(trace["tool_requests"][0]["executed"])
        self.assertEqual(trace["tool_requests"][0]["rejection"],
                         "tool_not_allowed")
        # nothing was dispatched: the dispatcher execution log stayed empty
        self.assertEqual(tools.EXECUTION_LOG, [])


# ---------------------------------------------------------------------------
# Safety invariants that must hold for the whole module
# ---------------------------------------------------------------------------
class TestSafetyInvariants(unittest.TestCase):

    SOURCE = (Path(__file__).resolve().parent.parent / "team.py"
              ).read_text(encoding="utf-8")

    def test_no_eval_or_exec_anywhere_in_team(self):
        # AST check: no actual eval()/exec() CALL may exist in team.py.
        # The module docstring is allowed to mention them while explaining
        # why model-generated code is never executed.
        import ast

        tree = ast.parse(self.SOURCE)
        offenders = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = getattr(func, "id", None) or getattr(func, "attr", None)
                if name in ("eval", "exec"):
                    offenders.append(f"line {node.lineno}: {name}()")
        self.assertEqual(offenders, [])

    def test_no_approval_or_ledger_call_in_team(self):
        for forbidden in ("approve_proposal", "ledger_payload",
                          "add_local_ledger_record", "insert into ledger"):
            self.assertNotIn(forbidden, self.SOURCE)

    def test_allowlists_contain_no_write_or_payment_tool(self):
        for tool_name in ALLOWED_TOOLS:
            self.assertNotIn(tool_name,
                             {"send_payment", "approve_payment",
                              "write_ledger", "delete_record"})
        for op_name in PARALLEL_ALLOWED_OPS:
            self.assertNotIn(op_name,
                             {"approve_payment", "write_ledger",
                              "send_payment"})

    def test_every_role_lacks_approval_power(self):
        # no role constant suggests an approver; approval stays with humans
        self.assertNotIn("approver", team.ROLES)
        self.assertNotIn("approver", team.SPECIALIST_ROLES)


if __name__ == "__main__":
    unittest.main()
