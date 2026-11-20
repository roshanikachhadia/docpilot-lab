"""Day 10 tests - HTTP layer of the local API over TestClient (D10-T02).

These tests exercise the FastAPI routes in api.py through an in-process
TestClient (no socket, no real server process, no network): the workbook's
recommended pattern for API tests when a framework is available.

Contract coverage mapped to the workbook (D10-T02 step 7):
  health, valid analysis, malformed input, unknown document ID,
  stale approval, replay, ledger unchanged before approval -
  plus the FastAPI-specific schema rejections (extra fields forbidden).

OFFLINE AND SAFE BY CONSTRUCTION
  * one temporary ApiState per test (temp SQLite + temp audit file):
    the task database and the recorded Day 9 evidence are never touched;
  * only known synthetic DEV document ids and bounded text input;
  * no network egress, no API key, no payment, no production auth;
    mode: local demonstration only; no payment, no external system, no
    production authentication.

Framework note: FastAPI + httpx are installed in this venv (versions in
evidence/day10/environment_versions.txt). If they were missing, this file
would report a skip and tests/test_handlers.py would still verify the
whole handler contract without a web framework.
"""
import tempfile
import unittest
from pathlib import Path

import api

try:
    from fastapi.testclient import TestClient
    HAVE_FASTAPI = True
    IMPORT_ERROR = None
except Exception as error:                      # pragma: no cover
    TestClient = None
    HAVE_FASTAPI = False
    IMPORT_ERROR = error


@unittest.skipUnless(HAVE_FASTAPI,
                     f"FastAPI TestClient unavailable: {IMPORT_ERROR!r}")
class HttpTestCase(unittest.TestCase):
    """Fresh app + state (temp DB/audit) per test."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="d10_api_"))
        state = api.ApiState(db_path=self.tmp / "api.sqlite",
                             audit_path=self.tmp / "audit.jsonl")
        self.state = state
        self.client = TestClient(api.create_app(state))

    def tearDown(self) -> None:
        for path in sorted(self.tmp.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            else:
                path.rmdir()
        self.tmp.rmdir()

    @staticmethod
    def proposal_of(response_json):
        return response_json["proposal"]

    @staticmethod
    def review_body(result, **extra):
        body = {"decision": "approved", "reviewer_id": "http-tester",
                "expected_hash":
                    result["proposal"]["proposal_hash"]}
        body.update(extra)
        return body


class TestHealthEndpoint(HttpTestCase):
    def test_health_returns_200_with_mode(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("local demonstration only", body["mode"])
        self.assertFalse(body["analyze_writes_ledger"])

    def test_health_writes_nothing(self):
        self.client.get("/health")
        self.assertEqual(self.state.ledger_count(), 0)


class TestAnalyzeEndpoint(HttpTestCase):
    def test_valid_analysis_returns_200_proposal(self):
        response = self.client.post("/analyze",
                                    json={"document_id": "dev-clean-001"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["run_id"].startswith("run-"))
        self.assertEqual(body["document_id"], "dev-clean-001")
        self.assertEqual(body["result_kind"], "proposal")
        self.assertIn(body["status"], ("proposed", "needs_review"))
        self.assertTrue(body["proposal"]["proposal_hash"])
        self.assertEqual(body["ledger_written"], False)

    def test_analyze_never_writes_the_ledger(self):
        for doc_id in ("dev-clean-001", "dev-high-value-007",
                       "dev-duplicate-004"):
            with self.subTest(doc_id=doc_id):
                response = self.client.post("/analyze",
                                            json={"document_id": doc_id})
                self.assertEqual(response.status_code, 200)
        self.assertEqual(self.state.ledger_count(), 0)

    def test_unknown_document_id_is_explicit_clarification(self):
        response = self.client.post("/analyze",
                                    json={"document_id": "ghost-000"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["result_kind"], "clarification")
        self.assertEqual(body["clarification"]["code"],
                         "UNKNOWN_DOCUMENT_ID")
        self.assertIsNone(body["proposal"])

    def test_bounded_text_input_is_accepted(self):
        text = ("Vendor: Http Co\nInvoice: H-1\nCurrency: INR\n"
                "Total: 30.00\nItem: Clip | 1 | 30.00\nTax: 0.00")
        response = self.client.post("/analyze", json={"text": text})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["input_kind"], "bounded_text")

    def test_missing_invoice_number_returns_clean_clarification(self):
        # Regression: text with a MISSING required invoice number used to
        # fall through a blocking workflow (missing + hard issue -> blocked)
        # into the proposal builder, where lab.ledger_payload() hit
        # record["invoice_number"].strip() on None -> uncaught
        # AttributeError -> HTTP 500 Internal Server Error. The analyze
        # handler must return a clean clarification instead.
        text = ("Vendor: Http Co\nCurrency: INR\nTotal: 99.00\n"
                "Item: Clip | 1 | 30.00\nTax: 0.00")   # no Invoice line
        response = self.client.post("/analyze", json={"text": text})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["result_kind"], "clarification")
        self.assertEqual(body["clarification"]["code"],
                         "MISSING_REQUIRED_FIELDS")
        self.assertIn("invoice_number", body["clarification"]["missing"])
        self.assertIsNone(body["proposal"])
        self.assertFalse(body["ledger_written"])
        self.assertEqual(self.state.ledger_count(), 0)

    def test_malformed_json_body_is_422(self):
        response = self.client.post(
            "/analyze", content=b"{not json",
            headers={"content-type": "application/json"})
        self.assertEqual(response.status_code, 422)

    def test_missing_body_is_422(self):
        # no body at all -> pydantic schema rejects before the handler
        response = self.client.post("/analyze")
        self.assertEqual(response.status_code, 422)

    def test_empty_object_reaches_handler_and_is_400(self):
        # both fields optional in schema -> {} passes the schema and the
        # handler enforces the one-of contract with an explicit code
        response = self.client.post("/analyze", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"]["code"],
                         "MISSING_INPUT")

    def test_unknown_field_is_rejected_by_schema(self):
        response = self.client.post(
            "/analyze", json={"document_id": "dev-clean-001",
                              "debug": True})
        self.assertEqual(response.status_code, 422)

    def test_path_field_is_rejected(self):
        response = self.client.post(
            "/analyze", json={"document_id": "dev-clean-001",
                              "path": r"C:\Windows\system32"})
        self.assertEqual(response.status_code, 422)

    def test_approved_true_is_rejected(self):
        response = self.client.post(
            "/analyze", json={"document_id": "dev-clean-001",
                              "approved": True})
        self.assertEqual(response.status_code, 422)

    def test_oversized_text_is_413_with_code(self):
        response = self.client.post(
            "/analyze", json={"text": "x" * (api.MAX_TEXT_CHARS + 1)})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["detail"]["code"],
                         "INPUT_TOO_LARGE")

    def test_both_inputs_is_400(self):
        response = self.client.post(
            "/analyze", json={"document_id": "dev-clean-001",
                              "text": "Vendor: X"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"]["code"],
                         "AMBIGUOUS_INPUT")

    def test_document_id_over_limit_is_413(self):
        response = self.client.post(
            "/analyze", json={"document_id": "d" * 200})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["detail"]["code"],
                         "INPUT_TOO_LARGE")


class TestRunsEndpoint(HttpTestCase):
    def test_run_lookup_returns_the_same_run(self):
        created = self.client.post("/analyze",
                                   json={"document_id": "dev-clean-001"})
        run_id = created.json()["run_id"]
        fetched = self.client.get(f"/runs/{run_id}")
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["run_id"], run_id)

    def test_unknown_run_is_404_with_code(self):
        response = self.client.get("/runs/run-nope")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"]["code"],
                         "RUN_NOT_FOUND")


class TestReviewEndpoint(HttpTestCase):
    def approve(self, doc_id="dev-clean-001", **extra):
        result = self.client.post("/analyze",
                                  json={"document_id": doc_id}).json()
        body = self.review_body(result, **extra)
        response = self.client.post(
            f"/proposals/{result['proposal']['proposal_id']}/review",
            json=body)
        return result, response

    def test_explicit_approval_executes_and_writes_one_row(self):
        result, response = self.approve(note="checked")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertFalse(body["replayed"])
        self.assertEqual(body["review"]["decision"], "approved")
        self.assertEqual(body["execution"]["status"], "executed")
        self.assertTrue(body["ledger_written"])
        self.assertEqual(self.state.ledger_count(), 1)

    def test_ledger_unchanged_before_approval(self):
        result = self.client.post("/analyze",
                                  json={"document_id": "dev-clean-001"}
                                  ).json()
        pid = result["proposal"]["proposal_id"]
        reject = self.client.post(f"/proposals/{pid}/review",
                                  json={"decision": "rejected",
                                        "reviewer_id": "http-tester",
                                        "expected_hash":
                                            result["proposal"]
                                            ["proposal_hash"]})
        self.assertEqual(reject.status_code, 200)
        self.assertEqual(reject.json()["execution"]["status"],
                         "not_attempted")
        self.assertEqual(self.state.ledger_count(), 0)

    def test_replay_of_identical_review_is_idempotent(self):
        result, first = self.approve()
        pid = result["proposal"]["proposal_id"]
        second = self.client.post(f"/proposals/{pid}/review",
                                  json=self.review_body(result))
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertFalse(first.json()["replayed"])
        self.assertTrue(second.json()["replayed"])
        self.assertEqual(second.json()["execution"]["status"],
                         "already_executed")
        self.assertEqual(self.state.ledger_count(), 1)

    def test_stale_hash_is_409_and_changes_nothing(self):
        result = self.client.post("/analyze",
                                  json={"document_id": "dev-clean-001"}
                                  ).json()
        pid = result["proposal"]["proposal_id"]
        response = self.client.post(f"/proposals/{pid}/review",
                                    json={"decision": "approved",
                                          "reviewer_id": "http-tester",
                                          "expected_hash": "0" * 64})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"]["code"],
                         "HASH_MISMATCH")
        self.assertEqual(self.state.ledger_count(), 0)

    def test_validation_failed_proposal_cannot_write_ledger(self):
        result, response = self.approve(doc_id="dev-bad-total-002")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["execution"]["code"], "VALIDATION_FAILED")
        self.assertFalse(body["ledger_written"])
        self.assertEqual(self.state.ledger_count(), 0)

    def test_new_review_of_executed_proposal_is_409_not_500(self):
        # Regression: register_proposal raises PROPOSAL_EXECUTED_IMMUTABLE
        # for an already-executed row; the handler must map it to a clean
        # 409 (found by the real-HTTP smoke run, which re-reviewed a
        # proposal executed by an earlier run).
        result, first = self.approve()
        pid = result["proposal"]["proposal_id"]
        # a DIFFERENT review (not the identical replay) after execution
        response = self.client.post(f"/proposals/{pid}/review",
                                    json={"decision": "rejected",
                                          "reviewer_id": "someone-else",
                                          "expected_hash":
                                              result["proposal"]
                                              ["proposal_hash"],
                                          "note": "changed my mind"})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"]["code"],
                         "PROPOSAL_EXECUTED_IMMUTABLE")
        # the executed ledger row is untouched
        self.assertEqual(self.state.ledger_count(), 1)

    def test_unknown_proposal_is_404(self):
        response = self.client.post("/proposals/prop-ghost/review",
                                    json={"decision": "approved",
                                          "reviewer_id": "t",
                                          "expected_hash": "0" * 64})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"]["code"],
                         "PROPOSAL_NOT_FOUND")

    def test_approved_true_is_rejected_by_schema(self):
        result = self.client.post("/analyze",
                                  json={"document_id": "dev-clean-001"}
                                  ).json()
        pid = result["proposal"]["proposal_id"]
        response = self.client.post(f"/proposals/{pid}/review",
                                    json={"decision": "approved",
                                          "approved": True,
                                          "reviewer_id": "t",
                                          "expected_hash":
                                              result["proposal"]
                                              ["proposal_hash"]})
        self.assertEqual(response.status_code, 422)

    def test_invalid_decision_is_rejected(self):
        result = self.client.post("/analyze",
                                  json={"document_id": "dev-clean-001"}
                                  ).json()
        pid = result["proposal"]["proposal_id"]
        response = self.client.post(f"/proposals/{pid}/review",
                                    json={"decision": "yolo",
                                          "reviewer_id": "t",
                                          "expected_hash":
                                              result["proposal"]
                                              ["proposal_hash"]})
        self.assertEqual(response.status_code, 422)

    def test_review_of_unknown_route_is_404(self):
        response = self.client.post("/execute/proposals/x",
                                    json={})
        self.assertEqual(response.status_code, 404)


class TestBindAndDocs(HttpTestCase):
    def test_app_serves_interactive_docs(self):
        response = self.client.get("/docs")
        self.assertEqual(response.status_code, 200)

    def test_openapi_lists_exactly_four_paths(self):
        schema = self.client.get("/openapi.json").json()
        self.assertEqual(sorted(schema["paths"]),
                         ["/analyze", "/health",
                          "/proposals/{proposal_id}/review",
                          "/runs/{run_id}"])

    def test_no_arbitrary_sql_or_execute_route_exists(self):
        schema = self.client.get("/openapi.json").json()
        for path in schema["paths"]:
            self.assertNotIn("sql", path.lower())
            self.assertNotIn("execute", path.lower())
            self.assertNotIn("file", path.lower())


if __name__ == "__main__":
    unittest.main()
