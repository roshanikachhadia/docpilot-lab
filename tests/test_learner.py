"""Eight exercises — EXPECTED TO FAIL until learner_tasks.py is implemented."""
import unittest
from decimal import Decimal
import learner_tasks as learner


class LearnerExercises(unittest.TestCase):
    def test_parse_decimal(self):
        self.assertEqual(learner.parse_decimal("0.10") + learner.parse_decimal("0.20"), Decimal("0.30"))
        for bad in ("-1", "NaN", "1.999", "₹10", "1e2", " 2", 0.2):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                learner.parse_decimal(bad)

    def test_missing_fields(self):
        self.assertEqual(learner.missing_fields({"vendor":"Demo", "invoice_number":"I-1", "total":0}), ["currency"])
        self.assertEqual(learner.missing_fields({}), ["vendor", "invoice_number", "currency", "total"])

    def test_compute_total(self):
        self.assertEqual(learner.compute_total([{"quantity":"3", "unit_price":"0.10"}], "0.20"), Decimal("0.50"))
        with self.assertRaises(ValueError):
            learner.compute_total([], "0.00")

    def test_choose_next_state(self):
        self.assertEqual(learner.choose_next_state([], [], False), "proposed")
        self.assertEqual(learner.choose_next_state([], ["currency"], False), "needs_info")
        self.assertEqual(learner.choose_next_state(["bad"], ["currency"], False), "blocked")
        self.assertEqual(learner.choose_next_state([], [], True), "blocked")

    def test_tokenize(self):
        self.assertEqual(learner.tokenize("Approval, APPROVAL: INR 5000.00!"), {"approval", "inr", "5000", "00"})

    def test_rank_chunks(self):
        chunks = [{"chunk_id":"b","text":"approval threshold"}, {"chunk_id":"a","text":"approval threshold"},
                  {"chunk_id":"c","text":"privacy"}]
        self.assertEqual(learner.rank_chunks("approval threshold", chunks, 2), ["a", "b"])
        self.assertEqual(learner.rank_chunks("elephants", chunks), [])

    def test_should_retry(self):
        self.assertTrue(learner.should_retry(2, 3, True))
        self.assertFalse(learner.should_retry(3, 3, True))
        self.assertFalse(learner.should_retry(0, 3, False))
        with self.assertRaises(ValueError):
            learner.should_retry(-1, 3, True)

    def test_precision_recall_f1(self):
        scores = learner.precision_recall_f1(6, 2, 4)
        self.assertAlmostEqual(scores["precision"], 0.75)
        self.assertAlmostEqual(scores["recall"], 0.6)
        self.assertAlmostEqual(scores["f1"], 2/3)
        self.assertEqual(learner.precision_recall_f1(0, 0, 0), {"precision":0.0,"recall":0.0,"f1":0.0})


if __name__ == "__main__":
    unittest.main()
