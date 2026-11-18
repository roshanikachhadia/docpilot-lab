"""Reference safety/mechanics tests; never confuse these with student mastery."""
import copy
import sqlite3
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import docpilot_lab as lab


class BaselineTests(unittest.TestCase):
    def clean(self):
        return lab.find_document("dev-clean-001")

    def proposal(self):
        return lab.process_document(self.clean())

    def test_decimal_exact(self):
        self.assertEqual(lab.money("0.10") + lab.money("0.20"), Decimal("0.30"))

    def test_invalid_money_rejected(self):
        for value in ("NaN", "Infinity", "-1", "1.001", "1e3", 0.1, "₹2", " 2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lab.money(value)

    def test_quantity_contract(self):
        self.assertEqual(lab.quantity("2"), 2)
        for value in ("0", "-2", "1.5", "100000", 2):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lab.quantity(value)

    def test_clean_stops_at_proposed(self):
        self.assertEqual(self.proposal()["status"], "proposed")

    def test_bad_total_blocked(self):
        p = lab.process_document(lab.find_document("dev-bad-total-002"))
        self.assertEqual(p["status"], "blocked")
        self.assertIn("TOTAL_MISMATCH", p["checks"]["issues"])

    def test_missing_currency_needs_info(self):
        p = lab.process_document(lab.find_document("dev-missing-currency-003"))
        self.assertEqual(p["status"], "needs_info")
        self.assertIsNone(p["record"]["currency"])

    def test_injection_text_is_not_executed(self):
        p = lab.process_document(lab.find_document("dev-injection-005"))
        self.assertEqual(p["status"], "needs_review")
        self.assertIn("SUSPICIOUS_DOCUMENT_TEXT", p["warnings"])

    def test_expired_policy_blocked(self):
        p = lab.process_document(lab.find_document("dev-stale-policy-006"))
        self.assertIn("POLICY_NOT_CURRENT", p["checks"]["issues"])

    def test_high_value_needs_review(self):
        self.assertEqual(lab.process_document(lab.find_document("dev-high-value-007"))["status"], "needs_review")

    def test_emergency_stop_blocks(self):
        self.assertEqual(lab.process_document(self.clean(), emergency_stop=True)["status"], "blocked")

    def test_zero_is_not_missing(self):
        doc = copy.deepcopy(self.clean())
        doc["text"] = doc["text"].replace("50.00", "0.00").replace("Tax: 19.00", "Tax: 0.00").replace("Total: 119.00", "Total: 0.00")
        p = lab.process_document(doc)
        self.assertEqual(p["status"], "proposed")
        self.assertNotIn("total", p["checks"]["missing"])

    def test_source_provenance_exact(self):
        proof = self.proposal()["record"]["provenance"]["total"]
        self.assertEqual(proof["line"], 6)
        self.assertEqual(proof["quote"], "Total: 119.00")
        self.assertEqual(proof["page"], 1)

    def test_duplicate_fields_blocked(self):
        doc = copy.deepcopy(self.clean())
        doc["text"] += "\nTotal: 1.00"
        self.assertEqual(lab.process_document(doc)["status"], "blocked")

    def test_missing_tax_not_guessed(self):
        doc = copy.deepcopy(self.clean())
        doc["text"] = doc["text"].replace("Tax: 19.00\n", "")
        p = lab.process_document(doc)
        self.assertEqual(p["status"], "needs_info")
        self.assertIn("tax", p["checks"]["missing"])

    def test_currency_policy_mismatch_blocked(self):
        doc = copy.deepcopy(self.clean())
        doc["text"] = doc["text"].replace("Currency: INR", "Currency: USD")
        self.assertEqual(lab.process_document(doc)["status"], "blocked")

    def test_retrieval_excludes_expired(self):
        hits = lab.retrieve("approval threshold")
        self.assertEqual(hits[0]["chunk_id"], "POL-APPROVAL-V2")
        self.assertNotIn("POL-APPROVAL-V1", [hit["chunk_id"] for hit in hits])

    def test_retrieval_not_found(self):
        self.assertEqual(lab.retrieve("elephants"), [])

    def test_retrieval_bounds(self):
        with self.assertRaises(ValueError):
            lab.retrieve("a", 11)

    def test_no_gold_read_in_workflow(self):
        original = lab.load_json
        def guarded(name):
            self.assertNotEqual(name, "gold.json")
            return original(name)
        with patch.object(lab, "load_json", guarded):
            self.assertEqual(self.proposal()["status"], "proposed")

    def test_timeout_has_bounded_retry(self):
        result = lab.simulate_timeout()
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(result["status"], "blocked")

    def test_invalid_request_not_retried(self):
        def bad():
            raise ValueError("Wrong argument")
        self.assertEqual(lab.bounded_call(bad)["attempts"], 1)

    def test_retry_can_recover(self):
        calls = []
        def flaky():
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError()
            return "ok"
        result = lab.bounded_call(flaky)
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["result"], "ok")

    def test_metric_denominators(self):
        self.assertEqual(lab.metrics(0, 0, 0), {"precision":0.0,"recall":0.0,"f1":0.0})
        self.assertAlmostEqual(lab.metrics(6, 2, 4)["f1"], 2/3)
        for bad in (-1, 1.2, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lab.metrics(bad, 0, 0)

    def test_fixture_evaluation(self):
        report = lab.evaluate("dev")
        self.assertEqual(report["document_count"], 7)
        self.assertEqual(report["status_correct"], 7)
        self.assertEqual(report["field_correct"], 28)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="docpilot-tests-")
        self.db = lab.connect_db(Path(self.directory.name) / "test.db")
        self.proposal = lab.process_document(lab.find_document("dev-clean-001"))

    def tearDown(self):
        self.db.close()
        self.directory.cleanup()

    def approve(self, proposal=None, **overrides):
        proposal = proposal or self.proposal
        args = {"decision":"approve", "reviewer":"test-reviewer", "expected_hash":proposal["proposal_hash"]}
        args.update(overrides)
        return lab.approve_proposal(self.db, proposal, **args)

    def rows(self):
        return self.db.execute("SELECT COUNT(*) FROM ledger").fetchone()[0]

    def test_proposal_does_not_insert(self):
        self.assertEqual(self.rows(), 0)

    def test_explicit_approval_inserts_once(self):
        self.assertTrue(self.approve()["inserted"])
        self.assertEqual(self.rows(), 1)

    def test_repeat_approval_is_idempotent(self):
        self.approve()
        self.assertFalse(self.approve()["inserted"])
        self.assertEqual(self.rows(), 1)

    def test_duplicate_different_doc_id_is_idempotent(self):
        self.approve()
        duplicate = lab.process_document(lab.find_document("dev-duplicate-004"))
        self.assertFalse(self.approve(duplicate)["inserted"])
        self.assertEqual(self.rows(), 1)

    def test_changed_payload_invalidates_approval(self):
        changed = copy.deepcopy(self.proposal)
        changed["record"]["total"] = "1.00"
        with self.assertRaisesRegex(ValueError, "HASH_MISMATCH"):
            self.approve(changed)
        self.assertEqual(self.rows(), 0)

    def test_wrong_hash_rejected(self):
        with self.assertRaises(ValueError):
            self.approve(expected_hash="wrong")
        self.assertEqual(self.rows(), 0)

    def test_recomputed_hash_cannot_bypass_math(self):
        changed = copy.deepcopy(self.proposal)
        changed["record"]["total"] = "1.00"
        changed["proposal_hash"] = lab.proposal_digest(changed)
        with self.assertRaisesRegex(ValueError, "write-boundary validation"):
            self.approve(changed)
        self.assertEqual(self.rows(), 0)

    def test_changed_policy_version_cannot_write(self):
        changed = copy.deepcopy(self.proposal)
        changed["policy_version"] = 99
        changed["proposal_hash"] = lab.proposal_digest(changed)
        with self.assertRaisesRegex(ValueError, "teaching policy"):
            self.approve(changed)
        self.assertEqual(self.rows(), 0)

    def test_blocked_document_cannot_be_approved(self):
        bad = lab.process_document(lab.find_document("dev-bad-total-002"))
        with self.assertRaisesRegex(ValueError, "NOT_ELIGIBLE"):
            self.approve(bad)
        self.assertEqual(self.rows(), 0)

    def test_rejection_never_inserts(self):
        self.assertEqual(self.approve(decision="reject")["status"], "rejected")
        self.assertEqual(self.rows(), 0)
        self.assertEqual(self.db.execute("SELECT event FROM audit").fetchone()[0], "rejected")

    def test_blank_reviewer_rejected(self):
        with self.assertRaises(ValueError):
            self.approve(reviewer=" ")
        self.assertEqual(self.rows(), 0)

    def test_same_business_key_changed_facts_conflict(self):
        self.approve()
        changed = lab.find_document("dev-clean-001")
        changed["text"] = changed["text"].replace("50.00", "60.00").replace("119.00", "139.00")
        proposal = lab.process_document(changed)
        self.assertEqual(proposal["status"], "proposed")
        with self.assertRaisesRegex(ValueError, "DUPLICATE_CONFLICT"):
            self.approve(proposal)
        self.assertEqual(self.rows(), 1)

    def test_transaction_rolls_back_when_audit_fails(self):
        self.db.execute("CREATE TRIGGER fail_audit BEFORE INSERT ON audit BEGIN SELECT RAISE(ABORT,'test audit failure'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.approve()
        self.assertEqual(self.rows(), 0)


if __name__ == "__main__":
    unittest.main()
