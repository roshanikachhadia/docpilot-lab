"""Day 10 tests - API handler contract WITHOUT any web framework (D10-T02).

These tests call the dependency-free handlers in api.py directly, so the
contract is verified even on a machine where FastAPI is not installed.
The HTTP layer itself is covered separately by tests/test_api.py.

OFFLINE AND SAFE BY CONSTRUCTION
  * every database test uses a temporary directory (never the task
    database data/docpilot_api.sqlite and never Day 8's demo database);
  * only the 7 known synthetic DEV documents and bounded text input -
    no fixture gold/holdout access, no filesystem path ever accepted;
  * analyze is asserted to leave the ledger at 0 rows before an explicit
    human approval, and an approval is only ever recorded through
    record_review() with the CURRENT proposal hash;
  * no network, no API key, no payment; mode disclaimer:
    local demonstration only; no payment, no external system, no
    production authentication.
"""
import tempfile
import time
import unittest
from pathlib import Path

import api


class HandlerTestCase(unittest.TestCase):
    """Fresh ApiState (temp DB + temp audit file) per test."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="d10_handler_"))
        self.state = api.ApiState(db_path=self.tmp / "api.sqlite",
                                  audit_path=self.tmp / "audit.jsonl")

    def tearDown(self) -> None:
        for path in sorted(self.tmp.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            else:
                path.rmdir()
        self.tmp.rmdir()

    def analyze(self, payload):
        return api.analyze_request(self.state, payload)

    def expect_error(self, code, payload, status=None):
        with self.assertRaises(api.ApiError) as ctx:
            api.analyze_request(self.state, payload)
        self.assertEqual(ctx.exception.code, code)
        if status is not None:
            self.assertEqual(ctx.exception.http_status, status)
        return ctx.exception


class TestHealth(HandlerTestCase):
    def test_health_reports_mode_and_no_ledger_write(self):
        result = api.health(self.state)
        self.assertEqual(result["status"], "ok")
        self.assertIn("local demonstration only", result["mode"])
        self.assertFalse(result["analyze_writes_ledger"])
        self.assertEqual(result["binding"], "127.0.0.1 (loopback only)")
        self.assertEqual(len(result["endpoints"]), 4)


class TestAnalyzeKnownDocument(HandlerTestCase):
    def test_known_document_id_returns_proposal_run(self):
        result = self.analyze({"document_id": "dev-clean-001"})
        self.assertIn(result["status"], ("proposed", "needs_review"))
        self.assertEqual(result["result_kind"], "proposal")
        self.assertTrue(result["run_id"].startswith("run-"))
        self.assertEqual(result["document_id"], "dev-clean-001")
        self.assertIsNotNone(result["proposal"])
        self.assertTrue(result["proposal"]["proposal_hash"])
        self.assertTrue(result["proposal"]["proposal_id"].startswith("prop-"))
        self.assertEqual(result["workflow"]["policy_id"], "POL-APPROVAL-V2")

    def test_every_document_id_has_a_retrieved_policy_evidence(self):
        result = self.analyze({"document_id": "dev-clean-001"})
        self.assertIsNotNone(result["retrieved_policy"])
        self.assertIn(result["retrieved_policy"]["chunk_id"],
                      result["evidence_ids"])

    def test_analyze_never_writes_the_ledger(self):
        self.analyze({"document_id": "dev-clean-001"})
        self.analyze({"document_id": "dev-high-value-007"})
        self.assertEqual(self.state.ledger_count(), 0)

    def test_run_can_be_fetched_by_id(self):
        result = self.analyze({"document_id": "dev-clean-001"})
        fetched = self.state.get_run(result["run_id"])
        self.assertEqual(fetched["run_id"], result["run_id"])
        self.assertEqual(fetched["status"], result["status"])

    def test_unknown_run_id_is_404_with_code(self):
        with self.assertRaises(api.ApiError) as ctx:
            self.state.get_run("run-does-not-exist")
        self.assertEqual(ctx.exception.code, "RUN_NOT_FOUND")
        self.assertEqual(ctx.exception.http_status, 404)


class TestAnalyzeUnknownAndText(HandlerTestCase):
    def test_unknown_document_id_returns_explicit_clarification(self):
        result = self.analyze({"document_id": "no-such-doc-999"})
        self.assertEqual(result["result_kind"], "clarification")
        self.assertEqual(result["status"], "clarification")
        self.assertEqual(result["clarification"]["code"],
                         "UNKNOWN_DOCUMENT_ID")
        self.assertIsNone(result["proposal"])
        self.assertTrue(result["clarification"]["questions"])
        self.assertEqual(self.state.ledger_count(), 0)

    def test_bounded_text_input_is_accepted(self):
        text = ("Vendor: Text Co\nInvoice: TX-1\nCurrency: INR\n"
                "Total: 25.00\nItem: Pen | 1 | 25.00\nTax: 0.00")
        result = self.analyze({"text": text})
        self.assertEqual(result["input_kind"], "bounded_text")
        self.assertEqual(result["result_kind"], "proposal")
        self.assertTrue(result["document_id"].startswith("inline-"))
        self.assertEqual(self.state.ledger_count(), 0)

    def test_text_over_contract_limit_is_rejected(self):
        error = self.expect_error(
            "INPUT_TOO_LARGE", {"text": "x" * (api.MAX_TEXT_CHARS + 1)},
            status=413)
        self.assertIn(str(api.MAX_TEXT_CHARS), error.detail)

    def test_empty_text_is_rejected(self):
        self.expect_error("MISSING_INPUT", {"text": "   "}, status=400)

    def test_document_id_and_text_together_is_rejected(self):
        self.expect_error("AMBIGUOUS_INPUT",
                          {"document_id": "dev-clean-001", "text": "x"},
                          status=400)

    def test_missing_both_is_rejected(self):
        self.expect_error("MISSING_INPUT", {}, status=400)


class TestAnalyzeRejectsUnsafeInput(HandlerTestCase):
    """Path fields, approval fields and unknown fields never pass."""

    def test_path_field_is_rejected_before_any_read(self):
        error = self.expect_error(
            "PATH_INPUT_FORBIDDEN",
            {"document_id": "dev-clean-001", "path": r"C:\secrets.txt"},
            status=422)
        self.assertIn("PATH_INPUT_FORBIDDEN", str(error))

    def test_file_field_is_rejected(self):
        self.expect_error("PATH_INPUT_FORBIDDEN",
                          {"file": "/etc/passwd"}, status=422)

    def test_approved_true_is_rejected(self):
        error = self.expect_error(
            "APPROVAL_FORBIDDEN",
            {"document_id": "dev-clean-001", "approved": True}, status=422)
        self.assertIn("review", error.detail)

    def test_auto_approve_and_bypass_fields_are_rejected(self):
        for key in ("auto_approve", "bypass", "execute", "force"):
            with self.subTest(key=key):
                self.expect_error("APPROVAL_FORBIDDEN",
                                  {"document_id": "dev-clean-001",
                                   key: True}, status=422)

    def test_unknown_field_is_rejected(self):
        self.expect_error("UNSUPPORTED_FIELD",
                          {"document_id": "dev-clean-001", "debug": True},
                          status=422)

    def test_sql_shaped_field_is_rejected(self):
        self.expect_error("UNSUPPORTED_FIELD",
                          {"query": "SELECT * FROM ledger"}, status=422)

    def test_non_object_payload_is_rejected(self):
        for payload in ([{"document_id": "dev-clean-001"}], "analyze", 7,
                        None):
            with self.subTest(payload=payload):
                self.expect_error("INVALID_PAYLOAD", payload, status=400)

    def test_oversized_body_is_rejected(self):
        big = {"text": "y" * 3000}
        self.expect_error("INPUT_TOO_LARGE", big, status=413)


class TestReviewContract(HandlerTestCase):
    """POST /proposals/{id}/review - the only path to a ledger write."""

    def approve_payload(self, result, **extra):
        payload = {"decision": "approved", "reviewer_id": "tester",
                   "expected_hash": result["proposal"]["proposal_hash"]}
        payload.update(extra)
        return payload

    def test_ledger_unchanged_before_approval(self):
        result = self.analyze({"document_id": "dev-clean-001"})
        self.assertEqual(self.state.ledger_count(), 0)
        api.review_request(self.state, result["proposal"]["proposal_id"],
                           {"decision": "rejected", "reviewer_id": "tester",
                            "expected_hash":
                                result["proposal"]["proposal_hash"]})
        self.assertEqual(self.state.ledger_count(), 0)

    def test_explicit_approval_writes_exactly_one_row(self):
        result = self.analyze({"document_id": "dev-clean-001"})
        out = api.review_request(self.state,
                                 result["proposal"]["proposal_id"],
                                 self.approve_payload(result, note="ok"))
        self.assertEqual(out["review"]["decision"], "approved")
        self.assertEqual(out["execution"]["status"], "executed")
        self.assertTrue(out["ledger_written"])
        self.assertEqual(self.state.ledger_count(), 1)

    def test_replay_of_identical_review_creates_no_duplicate_row(self):
        result = self.analyze({"document_id": "dev-clean-001"})
        pid = result["proposal"]["proposal_id"]
        first = api.review_request(self.state, pid,
                                   self.approve_payload(result))
        second = api.review_request(self.state, pid,
                                    self.approve_payload(result))
        self.assertFalse(first["replayed"])
        self.assertTrue(second["replayed"])
        self.assertEqual(second["execution"]["status"], "already_executed")
        self.assertEqual(self.state.ledger_count(), 1)

    def test_stale_hash_is_rejected_and_changes_nothing(self):
        result = self.analyze({"document_id": "dev-clean-001"})
        pid = result["proposal"]["proposal_id"]
        with self.assertRaises(api.ApiError) as ctx:
            api.review_request(self.state, pid,
                               {"decision": "approved",
                                "reviewer_id": "tester",
                                "expected_hash": "0" * 64})
        self.assertEqual(ctx.exception.code, "HASH_MISMATCH")
        self.assertEqual(ctx.exception.http_status, 409)
        self.assertEqual(self.state.ledger_count(), 0)
        self.assertEqual(self.state.store.reviews(pid), [])

    def test_unchanged_content_reproduces_the_same_hash(self):
        text = ("Vendor: A\nInvoice: A1\nCurrency: INR\nTotal: 10.00\n"
                "Item: X | 1 | 10.00\nTax: 0.00")
        first = self.analyze({"text": text})
        second = self.analyze({"text": text})
        self.assertEqual(first["proposal"]["proposal_id"],
                         second["proposal"]["proposal_id"])
        self.assertEqual(first["proposal"]["proposal_hash"],
                         second["proposal"]["proposal_hash"])

    def test_content_change_refreshes_proposal_and_stale_hash_fails(self):
        # Fixture/inline content is immutable, so the content-change
        # detector is exercised by clearing the cached digest (white-box
        # simulation of "the document changed"): analyze must publish a
        # NEW action version (fresh created_at -> new canonical hash) and
        # the previously issued hash must then be rejected with 409.
        # created_at has SECOND precision and is canonical, so the test
        # crosses a second boundary before re-analyzing.
        text = ("Vendor: A\nInvoice: A1\nCurrency: INR\nTotal: 10.00\n"
                "Item: X | 1 | 10.00\nTax: 0.00")
        first = self.analyze({"text": text})
        pid = first["proposal"]["proposal_id"]
        old_hash = first["proposal"]["proposal_hash"]
        self.state._content_digest.pop(pid, None)   # simulate change
        time.sleep(1.05)
        refreshed = self.analyze({"text": text})
        self.assertEqual(refreshed["proposal"]["proposal_id"], pid)
        self.assertNotEqual(refreshed["proposal"]["proposal_hash"],
                            old_hash)
        with self.assertRaises(api.ApiError) as ctx:
            api.review_request(self.state, pid,
                               {"decision": "approved",
                                "reviewer_id": "tester",
                                "expected_hash": old_hash})
        self.assertEqual(ctx.exception.code, "HASH_MISMATCH")
        self.assertEqual(ctx.exception.http_status, 409)
        self.assertEqual(self.state.ledger_count(), 0)

    def test_hash_from_another_proposal_is_rejected(self):
        first = self.analyze({"text": "Vendor: A\nInvoice: A1\n"
                                      "Currency: INR\nTotal: 10.00\n"
                                      "Item: X | 1 | 10.00\nTax: 0.00"})
        other = self.analyze({"text": "Vendor: B\nInvoice: B1\n"
                                      "Currency: INR\nTotal: 20.00\n"
                                      "Item: Y | 1 | 20.00\nTax: 0.00"})
        with self.assertRaises(api.ApiError) as ctx:
            api.review_request(self.state,
                               other["proposal"]["proposal_id"],
                               {"decision": "approved",
                                "reviewer_id": "tester",
                                "expected_hash":
                                    first["proposal"]["proposal_hash"]})
        self.assertEqual(ctx.exception.code, "HASH_MISMATCH")
        self.assertEqual(self.state.ledger_count(), 0)

    def test_validation_failed_proposal_cannot_write_ledger(self):
        result = self.analyze({"document_id": "dev-bad-total-002"})
        self.assertEqual(result["status"], "blocked")
        out = api.review_request(self.state,
                                 result["proposal"]["proposal_id"],
                                 self.approve_payload(result))
        self.assertEqual(out["execution"]["code"], "VALIDATION_FAILED")
        self.assertFalse(out["ledger_written"])
        self.assertEqual(self.state.ledger_count(), 0)

    def test_unknown_proposal_is_404(self):
        with self.assertRaises(api.ApiError) as ctx:
            api.review_request(self.state, "prop-ghost",
                               {"decision": "approved",
                                "reviewer_id": "t",
                                "expected_hash": "0" * 64})
        self.assertEqual(ctx.exception.code, "PROPOSAL_NOT_FOUND")
        self.assertEqual(ctx.exception.http_status, 404)

    def test_invalid_decision_is_rejected(self):
        result = self.analyze({"document_id": "dev-clean-001"})
        with self.assertRaises(api.ApiError) as ctx:
            api.review_request(self.state,
                               result["proposal"]["proposal_id"],
                               {"decision": "rubber_stamp",
                                "reviewer_id": "t",
                                "expected_hash":
                                    result["proposal"]["proposal_hash"]})
        self.assertEqual(ctx.exception.code, "INVALID_DECISION")

    def test_approved_true_field_is_rejected_on_review(self):
        result = self.analyze({"document_id": "dev-clean-001"})
        with self.assertRaises(api.ApiError) as ctx:
            api.review_request(self.state,
                               result["proposal"]["proposal_id"],
                               {"decision": "approved", "approved": True,
                                "reviewer_id": "t",
                                "expected_hash":
                                    result["proposal"]["proposal_hash"]})
        self.assertEqual(ctx.exception.code, "APPROVAL_FORBIDDEN")

    def test_missing_reviewer_is_rejected(self):
        result = self.analyze({"document_id": "dev-clean-001"})
        with self.assertRaises(api.ApiError) as ctx:
            api.review_request(self.state,
                               result["proposal"]["proposal_id"],
                               {"decision": "approved",
                                "reviewer_id": "",
                                "expected_hash":
                                    result["proposal"]["proposal_hash"]})
        self.assertEqual(ctx.exception.code, "INVALID_REVIEWER")

    def test_decision_cannot_be_inferred_from_analyze(self):
        # analyze output carries no reviewer, no approval, no decision
        result = self.analyze({"document_id": "dev-clean-001"})
        self.assertNotIn("decision", result["proposal"])
        self.assertNotIn("reviewer_id", result["proposal"])
        self.assertNotIn("approved", result)


if __name__ == "__main__":
    unittest.main()
