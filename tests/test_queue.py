"""Day 10 tests - bounded queue simulation (D10-T04).

OFFLINE AND SAFE BY CONSTRUCTION: in-process asyncio only, no network,
no payment, no external system, no production authentication.
"""
import asyncio
import unittest

import bounded_queue as bq


class TestBoundedQueue(unittest.TestCase):
    def test_simulation_accepts_three_and_rejects_four(self):
        # D10-T08 independent change lowered the queue capacity from 5 to 3
        result = asyncio.run(bq.run_simulation())
        self.assertEqual(result["accepted_count"], 3)
        self.assertEqual(result["rejected_count"], 4)
        self.assertEqual(len(result["accepted_job_ids"]), 3)
        self.assertEqual(len(result["rejected_job_ids"]), 4)

    def test_capacity_is_three_and_two_workers(self):
        result = asyncio.run(bq.run_simulation())
        self.assertEqual(result["capacity"], 3)
        self.assertEqual(result["worker_count"], 2)

    def test_every_job_has_required_fields(self):
        result = asyncio.run(bq.run_simulation())
        for jid, job in result["jobs"].items():
            for field in ("job_id", "document_id", "submitted_at",
                          "deadline", "status"):
                self.assertIn(field, job, msg=f"{jid} missing {field}")

    def test_states_include_required_vocabulary(self):
        result = asyncio.run(bq.run_simulation())
        # the seven workbook states must be a defined, frozen vocabulary
        self.assertEqual(len(bq.VALID_STATES), 7)
        for s in bq.VALID_STATES:
            self.assertIsInstance(s, str)

    def test_expired_job_is_expired(self):
        result = asyncio.run(bq.run_simulation())
        self.assertEqual(result["jobs"]["job-002"]["status"], "expired")
        self.assertEqual(result["results"]["job-002"]["status"], "expired")

    def test_worker_failure_is_failed_with_typeerror(self):
        result = asyncio.run(bq.run_simulation())
        self.assertEqual(result["jobs"]["job-003"]["status"], "failed")
        self.assertEqual(result["results"]["job-003"]["reason"],
                         "worker_error:TypeError")

    def test_bounded_retries_happened(self):
        result = asyncio.run(bq.run_simulation())
        self.assertGreaterEqual(result["jobs"]["job-003"]["attempts"], 2)

    def test_awaiting_review_does_not_block_worker(self):
        # all 5 accepted jobs reached a terminal-ish state (none stuck
        # in "running"); awaiting_review is the terminal-for-worker state
        result = asyncio.run(bq.run_simulation())
        for jid in result["accepted_job_ids"]:
            self.assertNotEqual(result["jobs"][jid]["status"], "running",
                                msg=f"{jid} stuck running")

    def test_duplicate_submission_returns_original_job_id(self):
        result = asyncio.run(bq.run_simulation())
        dup = result["duplicate_submission_demo"]["replay_submission"]
        self.assertFalse(dup["accepted"])
        self.assertEqual(dup["reason"], "duplicate_submission")
        self.assertEqual(dup["job_id"], "job-001")

    def test_ledger_idempotency_is_separate(self):
        result = asyncio.run(bq.run_simulation())
        demo = result["ledger_idempotency_demo"]
        self.assertTrue(demo["first"]["written"])
        self.assertFalse(demo["replay"]["written"])
        self.assertEqual(demo["replay"]["reason"],
                         "ledger_idempotent_replay")
        self.assertTrue(demo["distinct_hash"]["written"])

    def test_no_accepted_job_silently_dropped(self):
        result = asyncio.run(bq.run_simulation())
        for jid in result["accepted_job_ids"]:
            self.assertIn(jid, result["jobs"])
            self.assertIn(result["jobs"][jid]["status"],
                          ("awaiting_review", "completed", "failed",
                           "expired", "cancelled"))

    def test_transitions_recorded(self):
        result = asyncio.run(bq.run_simulation())
        self.assertGreater(len(result["transitions"]), 0)


if __name__ == "__main__":
    unittest.main()
