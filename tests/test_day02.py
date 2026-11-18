"""Day 2 tests - extraction (D02-T02), provenance (D02-T04), errors (D02-T07).

These tests are student-written for Day 2 (unlike tests/test_learner.py,
which is supplied and must not be edited).
"""
import unittest

import app
import ingest
import learner_tasks as learner

# The fictional training input from D02-T02 (task statement).
FICTIONAL_DOC = (
    "Vendor: Maple Stationery\n"
    "Invoice: INV-1001\n"
    "Currency: INR\n"
    "Item: Notebook | 2 | 250.00\n"
    "Tax: 90.00\n"
    "Total: 590.00"
)


class Day02ExtractionTests(unittest.TestCase):
    """D02-T02: extract_training_text() contract."""

    def test_ordinary_input(self):
        """Case 1: ordinary documented input parses to clean string fields."""
        result = ingest.extract_training_text(FICTIONAL_DOC, "doc-t02-ordinary")
        self.assertEqual(result["document_id"], "doc-t02-ordinary")
        # the complete original source text is preserved byte-for-byte
        self.assertEqual(result["source_text"], FICTIONAL_DOC)
        fields = result["fields"]
        self.assertEqual(fields["vendor"], "Maple Stationery")
        self.assertEqual(fields["invoice_number"], "INV-1001")
        self.assertEqual(fields["currency"], "INR")
        self.assertEqual(fields["tax"], "90.00")
        self.assertEqual(fields["total"], "590.00")
        self.assertEqual(fields["lines"], [
            {"description": "Notebook", "quantity": "2", "unit_price": "250.00"}
        ])
        # money stays strings - never floats
        self.assertIsInstance(fields["total"], str)
        self.assertIsInstance(fields["lines"][0]["unit_price"], str)
        # a clean document produces no issues
        self.assertEqual(result["issues"], [])

    def test_extra_spaces_are_trimmed_raw_kept(self):
        """Case 2: surrounding spaces are trimmed; raw values kept beside."""
        messy = (
            "Vendor:    Maple Stationery   \n"
            "Invoice:  INV-1001\n"
            "Currency: INR  \n"
            "Item:   Notebook | 2 | 250.00  \n"
            "Tax: 90.00\n"
            "Total:   590.00  "
        )
        result = ingest.extract_training_text(messy, "doc-t02-spaces")
        fields = result["fields"]
        self.assertEqual(fields["vendor"], "Maple Stationery")
        self.assertEqual(fields["invoice_number"], "INV-1001")
        self.assertEqual(fields["total"], "590.00")
        self.assertEqual(fields["lines"][0]["description"], "Notebook")
        # raw (untrimmed) value kept BESIDE the normalized one
        self.assertEqual(result["raw_values"]["vendor"], "    Maple Stationery   ")
        self.assertEqual(result["raw_values"]["total"], "   590.00  ")
        # source text itself is untouched
        self.assertEqual(result["source_text"], messy)
        self.assertEqual(result["issues"], [])

    def test_missing_total_creates_missing_total(self):
        """Case 3: no Total label -> total is None + missing_total issue."""
        text = (
            "Vendor: Maple Stationery\n"
            "Invoice: INV-1001\n"
            "Currency: INR\n"
            "Item: Notebook | 2 | 250.00\n"
            "Tax: 90.00"
        )
        result = ingest.extract_training_text(text, "doc-t02-missing-total")
        self.assertIsNone(result["fields"]["total"])
        codes = [issue["code"] for issue in result["issues"]]
        self.assertIn("missing_total", codes)
        # every other field still extracted
        self.assertEqual(result["fields"]["vendor"], "Maple Stationery")
        self.assertEqual(result["fields"]["tax"], "90.00")

    def test_conflicting_duplicate_totals_are_ambiguous(self):
        """Case 4: duplicate conflicting Totals -> ambiguous_total with BOTH
        candidate values and BOTH observed spans; never last-value-wins."""
        text = (
            "Vendor: Maple Stationery\n"
            "Invoice: INV-1001\n"
            "Currency: INR\n"
            "Item: Notebook | 2 | 250.00\n"
            "Tax: 90.00\n"
            "Total: 590.00\n"
            "Total: 610.00"
        )
        result = ingest.extract_training_text(text, "doc-t02-ambiguous")
        fields = result["fields"]
        # no winner is chosen (in particular NOT the last value)
        self.assertIsNone(fields["total"])
        issue = next(i for i in result["issues"] if i["code"] == "ambiguous_total")
        self.assertEqual(issue["candidates"], ["590.00", "610.00"])
        self.assertEqual(len(issue["spans"]), 2)
        # both spans are real, observed character spans into the source text
        for candidate, (start, end) in zip(issue["candidates"], issue["spans"]):
            self.assertEqual(text[start:end], candidate)
        # missing_total must NOT fire: totals exist, they conflict
        codes = [i["code"] for i in result["issues"]]
        self.assertNotIn("missing_total", codes)

    def test_malformed_item_line_creates_issue(self):
        """Malformed Item lines create an extraction issue, not a partial item."""
        text = (
            "Vendor: Maple Stationery\n"
            "Item: Notebook | 2\n"
            "Total: 590.00"
        )
        result = ingest.extract_training_text(text, "doc-t02-bad-item")
        codes = [i["code"] for i in result["issues"]]
        self.assertIn("malformed_item_line", codes)
        # the malformed line is NOT added as a half-built item
        self.assertIsNone(result["fields"]["lines"])
        # the observed span points at the raw item value
        issue = next(i for i in result["issues"] if i["code"] == "malformed_item_line")
        start, end = issue["spans"][0]
        self.assertEqual(text[start:end], "Notebook | 2")

    def test_dev_fixture_adaptation(self):
        """A development fixture adapts doc_id -> document_id with metadata."""
        dev_docs = ingest.load_development_documents()
        first = next(d for d in dev_docs if d["doc_id"] == "dev-clean-001")
        result = ingest.extract_fixture_record(first)
        self.assertEqual(result["document_id"], "dev-clean-001")
        self.assertEqual(result["fields"]["total"], "119.00")
        self.assertEqual(result["fields"]["vendor"], "Demo Stationery")
        # source metadata preserved beside the parse result
        self.assertEqual(result["source_metadata"]["source"]["file"],
                         "synthetic_invoice_001.txt")
        self.assertEqual(result["source_metadata"]["split"], "dev")
        # the input record was not mutated
        self.assertEqual(set(first.keys()),
                         {"doc_id", "split", "source", "policy_id", "text"})

    def test_holdout_records_are_rejected(self):
        """extract_fixture_record refuses anything that is not a dev record."""
        with self.assertRaises(ValueError):
            ingest.extract_fixture_record({"split": "holdout", "doc_id": "x",
                                           "text": "Total: 1.00"})


class Day02SchemaTests(unittest.TestCase):
    """D02-T03: schema card, missing_fields, validate_types, supplier->vendor."""

    def test_complete_record_has_no_missing(self):
        record = {"vendor": "Demo", "invoice_number": "I-1",
                  "currency": "INR", "total": "119.00"}
        self.assertEqual(learner.missing_fields(record), [])

    def test_whitespace_only_vendor_is_missing(self):
        """Scenario D02-S02: blank vendor stays missing before AND after
        whitespace normalization; the packet cannot claim readiness."""
        record = {"vendor": "   ", "invoice_number": "I-1",
                  "currency": "INR", "total": "119.00"}
        self.assertEqual(learner.missing_fields(record), ["vendor"])
        normalized = {**record, "vendor": record["vendor"].strip()}
        self.assertEqual(learner.missing_fields(normalized), ["vendor"])

    def test_missing_fields_order_and_zero_is_present(self):
        # order: vendor, invoice_number, currency, total
        self.assertEqual(learner.missing_fields({}),
                         ["vendor", "invoice_number", "currency", "total"])
        # numeric 0 is PRESENT (explicit check, not generic truthiness)
        record = {"vendor": "Demo", "invoice_number": "I-1", "total": 0}
        self.assertEqual(learner.missing_fields(record), ["currency"])

    def test_validate_types_rejects_list_vendor_and_dict_total(self):
        record = {"vendor": ["Demo"], "invoice_number": "I-1",
                  "currency": "INR", "total": {"amount": "119.00"}}
        problems = ingest.validate_types(record)
        self.assertEqual(problems, [
            "vendor: expected string, got list",
            "total: expected string, got dict",
        ])
        # present-but-wrong-type is a TYPE error, not a missing key
        self.assertEqual(learner.missing_fields(record), [])

    def test_validate_types_accepts_clean_record_and_ignores_metadata(self):
        record = {"vendor": "Demo", "invoice_number": "I-1",
                  "currency": "INR", "total": "119.00",
                  # unknown metadata: preserved, not type-checked
                  "policy_id": {"nested": ["opaque", 1]},
                  "note": 42}
        self.assertEqual(ingest.validate_types(record), [])

    def test_supplier_maps_to_vendor_at_boundary(self):
        record = {"supplier": "  Demo Stationery ", "currency": "INR",
                  "total": "119.00"}
        mapped, warnings = ingest.map_supplier_to_vendor(record)
        self.assertEqual(mapped["vendor"], "Demo Stationery")  # trimmed
        self.assertNotIn("supplier", mapped)  # one canonical name only
        self.assertEqual(warnings, ["renamed_supplier_to_vendor"])
        # input not mutated
        self.assertIn("supplier", record)

    def test_supplier_vendor_conflict_is_explicit(self):
        record = {"supplier": "Old Name Ltd", "vendor": "New Name Ltd",
                  "currency": "INR", "total": "119.00"}
        mapped, warnings = ingest.map_supplier_to_vendor(record)
        # canonical key kept, both names not carried through...
        self.assertEqual(mapped["vendor"], "New Name Ltd")
        self.assertNotIn("supplier", mapped)
        # ...but the conflict is recorded with BOTH raw values, visible
        self.assertEqual(len(warnings), 1)
        self.assertTrue(warnings[0].startswith("supplier_vendor_conflict:"))
        self.assertIn("Old Name Ltd", warnings[0])
        self.assertIn("New Name Ltd", warnings[0])

    def test_equal_supplier_vendor_merge_without_conflict(self):
        record = {"supplier": "Demo", "vendor": "Demo"}
        mapped, warnings = ingest.map_supplier_to_vendor(record)
        self.assertEqual(mapped["vendor"], "Demo")
        self.assertEqual(warnings, ["renamed_supplier_to_vendor"])


class Day02ProvenanceTests(unittest.TestCase):
    """D02-T04: field-evidence objects and verify_evidence()."""

    def test_evidence_for_vendor_invoice_number_and_total(self):
        result = ingest.extract_training_text(FICTIONAL_DOC, "doc-t04")
        fields_seen = [entry["field"] for entry in result["evidence"]]
        self.assertEqual(fields_seen, ["vendor", "invoice_number", "total"])
        for entry in result["evidence"]:
            # the five documented keys, nothing else invented
            self.assertEqual(
                sorted(entry.keys()),
                ["document_id", "field", "locator", "quote", "value"],
            )
            self.assertEqual(entry["document_id"], "doc-t04")
            loc = entry["locator"]
            # observed character span matches the quote exactly
            self.assertEqual(result["source_text"][loc["start"]:loc["end"]],
                             entry["quote"])
            self.assertIn(entry["quote"], result["source_text"])
            self.assertEqual(loc["kind"], "char_span")
            self.assertNotIn("page", loc)  # no page number is ever invented
            # evidence verifies clean against its own source
            self.assertEqual(
                ingest.verify_evidence(result["source_text"], entry,
                                       "doc-t04"), [])

    def test_normalized_value_raw_and_quote_stay_separate(self):
        result = ingest.extract_training_text(
            "Vendor:    Maple Stationery   \nTotal: 590.00", "doc-t04-sep")
        vendor_ev = next(e for e in result["evidence"] if e["field"] == "vendor")
        # normalized value, untrimmed raw, and source quote are three
        # separate representations - none overwrites another
        self.assertEqual(vendor_ev["value"], "Maple Stationery")
        self.assertEqual(result["raw_values"]["vendor"],
                         "    Maple Stationery   ")
        self.assertEqual(vendor_ev["quote"], "Maple Stationery")

    def test_changed_digit_invalidates_evidence(self):
        result = ingest.extract_training_text(FICTIONAL_DOC, "doc-t04-digit")
        total_ev = next(e for e in result["evidence"] if e["field"] == "total")
        tampered = dict(total_ev)
        tampered["quote"] = "598.00"  # one digit changed: 590.00 -> 598.00
        problems = ingest.verify_evidence(result["source_text"], tampered,
                                          "doc-t04-digit")
        self.assertIn("quote_not_found", problems)
        self.assertIn("locator_does_not_match_quote", problems)
        # invalid evidence is marked VISIBLY, not hidden
        status = ingest.evidence_status(result["source_text"], tampered,
                                        "doc-t04-digit")
        self.assertTrue(status.startswith("INVALID:"))

    def test_mismatched_document_id_is_rejected(self):
        result = ingest.extract_training_text(FICTIONAL_DOC, "doc-t04-real")
        vendor_ev = next(e for e in result["evidence"] if e["field"] == "vendor")
        wrong = dict(vendor_ev)
        wrong["document_id"] = "doc-someone-else"
        problems = ingest.verify_evidence(result["source_text"], wrong,
                                          "doc-t04-real")
        self.assertIn("document_id_mismatch", problems)
        # and the same object passes when the id matches
        self.assertEqual(
            ingest.verify_evidence(result["source_text"], vendor_ev,
                                   "doc-t04-real"), [])

    def test_ambiguous_total_keeps_two_provable_candidates(self):
        text = ("Vendor: Maple Stationery\nInvoice: INV-1\nCurrency: INR\n"
                "Total: 590.00\nTotal: 610.00")
        result = ingest.extract_training_text(text, "doc-t04-amb")
        total_ev = [e for e in result["evidence"] if e["field"] == "total"]
        self.assertEqual([e["value"] for e in total_ev],
                         ["590.00", "610.00"])
        for entry in total_ev:
            self.assertEqual(ingest.verify_evidence(text, entry,
                                                    "doc-t04-amb"), [])

    def test_fixture_evidence_carries_the_actual_source_path(self):
        dev_docs = ingest.load_development_documents()
        first = next(d for d in dev_docs if d["doc_id"] == "dev-clean-001")
        result = ingest.extract_fixture_record(first)
        for entry in result["evidence"]:
            path = entry["locator"]["source_path"]
            self.assertTrue(path.endswith("documents.json"))
            self.assertTrue(ingest.verify_evidence(result["source_text"], entry,
                                                   "dev-clean-001") == [])

    def test_missing_total_has_no_total_evidence(self):
        result = ingest.extract_training_text(
            "Vendor: Maple Stationery\nCurrency: INR", "doc-t04-none")
        self.assertEqual(
            [e["field"] for e in result["evidence"]], ["vendor"])
        # nothing is fabricated as evidence for an absent total


class Day02ErrorTableTests(unittest.TestCase):
    """D02-T07: the eight-case failure table and its regression cycle."""

    # The eight fictional cases: (name, text, tamper_evidence,
    # expected_status, expected_issue_codes). Predictions were stated in
    # evidence/day02/07-error-table.txt BEFORE the first run.
    EIGHT_CASES = [
        ("1 clean document",
         "Vendor: Maple Stationery\nInvoice: INV-101\nCurrency: INR\n"
         "Item: Notebook | 2 | 250.00\nTax: 90.00\nTotal: 590.00",
         False, "ready", []),
        ("2 missing total",
         "Vendor: Maple Stationery\nInvoice: INV-102\nCurrency: INR\n"
         "Item: Notebook | 2 | 250.00\nTax: 90.00",
         False, "needs_review", ["missing_total"]),
        ("3 blank vendor",
         "Vendor:   \nInvoice: INV-103\nCurrency: INR\nTotal: 590.00",
         False, "needs_review",
         ["empty_value", "missing_field:vendor"]),
        ("4 duplicate conflicting total",
         "Vendor: Maple Stationery\nInvoice: INV-104\nCurrency: INR\n"
         "Item: Notebook | 2 | 250.00\nTax: 90.00\n"
         "Total: 590.00\nTotal: 610.00",
         False, "needs_review", ["ambiguous_total"]),
        ("5 decimal-format ambiguity",
         "Vendor: Maple Stationery\nInvoice: INV-105\nCurrency: INR\n"
         "Total: 590,00",
         False, "needs_review",
         ["total: not a valid decimal string"]),
        ("6 OCR-like letter substitution",
         "Vendor: Maple Stationery\nInvoice: INV-106\nCurrency: INR\n"
         "Item: Gadget | 1 | 100.00\nTax: 8.00\nTotal: 1O0.00",
         False, "needs_review", ["total_mismatch"]),
        ("7 wrong document ID in evidence",
         "Vendor: Maple Stationery\nInvoice: INV-101\nCurrency: INR\n"
         "Item: Notebook | 2 | 250.00\nTax: 90.00\nTotal: 590.00",
         True, "needs_review", ["evidence_document_id_mismatch"]),
        ("8 total mismatch",
         "Vendor: Maple Stationery\nInvoice: INV-108\nCurrency: INR\n"
         "Item: Notebook | 2 | 250.00\nItem: Pen Set | 1 | 100.00\n"
         "Tax: 108.00\nTotal: 700.00",
         False, "needs_review", ["total_mismatch"]),
    ]

    def test_case5_unreadable_decimal_total_rejected_at_boundary(self):
        """REGRESSION (D02-T07 case 5): a totals-only document whose stated
        total is not a readable decimal ('590,00' - comma as decimal
        separator) must NOT pass as ready.

        Hypothesis (stated before the fix): no gate enforced the schema
        card's rule 'total is a decimal string at the input boundary'
        whenever arithmetic never runs - extraction keeps strings (by
        design) and compare_totals only runs when line items exist, so a
        totals-only document skipped every format check.
        """
        fields = {"vendor": "Maple Stationery", "invoice_number": "INV-105",
                  "currency": "INR", "total": "590,00"}
        problems = ingest.validate_types(fields)
        self.assertTrue(
            any(p.startswith("total: not a valid decimal string")
                for p in problems),
            f"boundary decimal rule not enforced, got {problems}")

        # end-to-end: the packet must be needs_review, never ready
        text = ("Vendor: Maple Stationery\nInvoice: INV-105\n"
                "Currency: INR\nTotal: 590,00")
        packet = app.run_extraction_pipeline(text, "doc-t07")
        self.assertEqual(packet["status"], "needs_review")
        self.assertTrue(
            any(p.startswith("total: not a valid decimal string")
                for p in packet["issues"]),
            f"case 5 not routed to review, got {packet['issues']}")

    def test_eight_failure_cases_match_predictions(self):
        """All eight T07 cases behave exactly as predicted (status + codes)."""
        for name, text, tamper, exp_status, exp_codes in self.EIGHT_CASES:
            packet = app.run_extraction_pipeline(text, "doc-t07",
                                                 tamper_evidence=tamper)
            with self.subTest(case=name):
                self.assertEqual(packet["status"], exp_status)
                for code in exp_codes:
                    self.assertTrue(
                        any(actual == code or actual.startswith(code)
                            for actual in packet["issues"]),
                        f"{name}: expected issue {code!r} in "
                        f"{packet['issues']}")


class Day02ReviewPacketTests(unittest.TestCase):
    """D02-T08: the inspectable review packet and the PO transfer."""

    def test_packet_has_required_keys_and_questions(self):
        packet = app.assemble_review_packet(app.FICTIONAL_MISMATCH_DOC,
                                            "doc-t08")
        for key in ("document_id", "normalized_fields", "field_evidence",
                    "computed_values", "issues", "status", "questions"):
            self.assertIn(key, packet)
        self.assertEqual(packet["document_id"], "doc-t08")
        self.assertEqual(packet["status"], "needs_review")

    def test_stated_and_computed_totals_shown_separately(self):
        packet = app.assemble_review_packet(app.FICTIONAL_MISMATCH_DOC,
                                            "doc-t08-sep")
        computed = packet["computed_values"]
        # both totals survive, side by side, neither overwrites the other
        self.assertEqual(computed["stated_total"], "700.00")
        self.assertEqual(computed["computed_total"], "708.00")
        self.assertIs(computed["total_mismatch"], True)
        # the source fact is also present in normalized_fields
        self.assertEqual(packet["normalized_fields"]["total"], "700.00")

    def test_arithmetic_inputs_carry_provenance(self):
        packet = app.assemble_review_packet(app.FICTIONAL_MISMATCH_DOC,
                                            "doc-t08-arith")
        inputs = packet["computed_values"]["arithmetic_inputs"]
        self.assertEqual(len(inputs), 3)          # 2 line items + tax
        text = app.FICTIONAL_MISMATCH_DOC
        for entry in inputs:
            loc = entry["locator"]
            self.assertEqual(loc["kind"], "char_span")
            self.assertNotIn("page", loc)         # no invented page numbers
            self.assertEqual(text[loc["start"]:loc["end"]], entry["quote"])

    def test_missing_tax_asks_the_specific_question(self):
        packet = app.assemble_review_packet(app.FICTIONAL_MISSING_TAX_DOC,
                                            "doc-t08-notax")
        self.assertIn("tax_missing_for_total", packet["issues"])
        self.assertIn(
            "Provide the missing tax amount or an explicit zero-tax "
            "statement.",
            packet["questions"])
        # tax is never assumed zero: no computed total was produced
        self.assertIsNone(packet["computed_values"]["computed_total"])

    def test_po_packet_uses_different_optional_field_and_rules(self):
        packet = app.build_po_packet(app.PO_TRAINING_DOC, "doc-t08-po")
        # the DIFFERENT optional field this packet features
        self.assertEqual(packet["normalized_fields"]["delivery_date"],
                         "2026-12-05")
        # no invoice number is demanded of a purchase order
        self.assertNotIn("missing_field:invoice_number", packet["issues"])
        self.assertEqual(packet["status"], "ready")
        # invoice-specific tax arithmetic deliberately NOT reused
        self.assertIn("tax NOT applied", packet["computed_values"]["formula"])
        self.assertEqual(packet["computed_values"]["stated_total"], "5000.00")
        self.assertEqual(packet["computed_values"]["computed_total"],
                         "5000.00")
        # same evidence rules: five keys, char spans, no page key
        for entry in packet["field_evidence"]:
            self.assertEqual(sorted(entry.keys()),
                             ["document_id", "field", "locator", "quote",
                              "value"])
            self.assertEqual(entry["document_id"], "doc-t08-po")
            self.assertNotIn("page", entry["locator"])
            self.assertEqual(
                ingest.verify_evidence(app.PO_TRAINING_DOC, entry,
                                       "doc-t08-po"), [])

    def test_po_unknown_label_fails_clearly(self):
        """A PO line the PO parser does not document fails visibly."""
        text = app.PO_TRAINING_DOC + "\nApprover: Mr. Rao"
        packet = app.build_po_packet(text, "doc-t08-po-bad")
        self.assertIn("unsupported_label", packet["issues"])
        self.assertEqual(packet["status"], "needs_review")


if __name__ == "__main__":
    unittest.main()
