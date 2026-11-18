"""Dotpilot-lab - Day 1 regression tests (D01-T07).

OWNER
    STUDENT-OWNED (learner code). NOT part of the supplied reference kit.

IMPORTS
    Only student-owned functions: `app` and `ingest`. The supplied
    reference (docpilot_lab, learner_tasks) is never imported here, so a
    green run of this file says nothing and nothing about the reference
    suite - the counts are kept separate on purpose (D01-T07 step 2).

WHAT IS COVERED (step 1 started with three tests; steps 3-4 added two
more; a purity check makes six)
    1. clean input gets a result
    2. missing total produces missing_total
    3. unknown observation stops for review
    4. empty total ('') is rejected            <- deliberately fails
                                                  while validate_record
                                                  accepts '' (step 3)
    5. unexpected extra fields preserved + flagged (step 4 decision)
    6. normalize_document never mutates its input (purity)

RUN
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -p test_day01.py -v
"""
import unittest

import app
from ingest import normalize_document


class Day01ContractTests(unittest.TestCase):
    """Focused checks over the student-owned Day 1 pipeline."""

    # -- test 1: clean input gets a result (step 1) --------------------
    def test_clean_input_gets_a_result(self):
        raw = {
            "document_id": "inv-clean-01",
            "supplier": "Maple Stationery",
            "currency": "INR",
            "total": "1250.00",
            "due_date": None,
        }
        record, warnings = normalize_document(raw)
        self.assertEqual(warnings, [])
        flags = app.compute_review_flags(record, app.CURRENT_POLICY)
        review = app.format_review(record, flags)
        self.assertEqual(review["status"], "ready_for_checks")
        self.assertEqual(review["issues"], [])
        self.assertEqual(review["document_id"], "inv-clean-01")

    # -- test 2: missing total produces missing_total (step 1) ---------
    def test_missing_total_produces_missing_total(self):
        raw = {
            "document_id": "inv-missing-01",
            "supplier": "Maple Stationery",
            "currency": "INR",
            "due_date": None,
        }
        record, warnings = normalize_document(raw)
        self.assertIn("missing_total", warnings)   # reported, not hidden
        self.assertNotIn("total", record)          # never invented
        self.assertEqual(app.validate_record(record), ["missing_total"])
        review = app.format_review(
            record,
            app.compute_review_flags(record, app.CURRENT_POLICY),
        )
        self.assertEqual(review["status"], "needs_review")
        self.assertEqual(review["issues"], ["missing_total"])

    # -- test 3: unknown observation stops for review (step 1) ---------
    def test_unknown_observation_stops_for_review(self):
        self.assertEqual(
            app.choose_next_action("totals_disagree_with_lines"),
            "stop_for_review",
        )
        self.assertEqual(app.choose_next_action(""), "stop_for_review")
        self.assertEqual(app.choose_next_action(None), "stop_for_review")
        # the three recognised observations still work
        self.assertEqual(
            app.choose_next_action("missing_text"), "request_extraction"
        )
        self.assertEqual(
            app.choose_next_action("missing_policy"), "search_policy"
        )
        self.assertEqual(
            app.choose_next_action("complete"), "prepare_review"
        )


    # -- test 4: empty total is rejected (step 3 - deliberately fails
    #    while validate_record accepts an empty string) ----------------
    def test_empty_total_is_rejected(self):
        record = {
            "document_id": "inv-empty-01",
            "supplier": "Maple Stationery",
            "currency": "INR",
            "total": "",
        }
        self.assertEqual(app.validate_record(record), ["empty_total"])


    # -- test 5: unexpected extra fields (step 4) ----------------------
    #    DECISION, made explicitly rather than by accident:
    #    harmless metadata is PRESERVED at the normalize boundary (never
    #    silently dropped) and IGNORED at the validated boundary (an extra
    #    key is not a validity error, and it can never mask a real one).
    def test_unexpected_extra_fields_are_preserved_and_flagged(self):
        raw = {
            "document_id": "inv-extra-01",
            "supplier": "Maple Stationery",
            "currency": "INR",
            "total": "5.00",
            "scan_batch": "B-77",
        }
        record, warnings = normalize_document(raw)
        # preserved, not dropped ...
        self.assertEqual(record.get("scan_batch"), "B-77")
        # ... and visible as a warning, not silently absorbed ...
        self.assertIn("preserved_extra_field:scan_batch", warnings)
        # ... and NOT treated as a validity error by itself.
        self.assertEqual(app.validate_record(record), [])
        # An extra field must not mask a real defect either:
        raw_bad = {
            "document_id": "inv-extra-02",
            "supplier": "Maple Stationery",
            "currency": "INR",
            "scan_batch": "B-77",
        }
        record_bad, _ = normalize_document(raw_bad)
        self.assertEqual(app.validate_record(record_bad), ["missing_total"])

    # -- test 6: purity of normalize_document --------------------------
    def test_normalize_never_mutates_its_input(self):
        raw = {
            "document_id": "inv-pure-01",
            "supplier": "  Maple Stationery  ",
            "currency": "INR",
            "total": "1.00",
        }
        before = dict(raw)
        record, warnings = normalize_document(raw)
        self.assertEqual(raw, before)                 # input untouched
        self.assertEqual(record["supplier"], "Maple Stationery")  # copy trimmed
        self.assertIn("trimmed_supplier_whitespace", warnings)


if __name__ == "__main__":
    unittest.main()
