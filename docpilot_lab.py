"""DocPilot offline teaching reference — deterministic, not a live AI agent.

Python 3.11+ standard library only. All documents and policies are fictional.
The demo proposes actions but NEVER approves them or writes a ledger.
Only the explicit `approve` command can write to a user-selected local database.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import unittest
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
FIXTURE_AS_OF = "2026-11-11"  # Fixed experiment date, NOT today's date.
MODE = "deterministic teaching reference; no LLM, OCR, network or real payment"
REQUIRED = ("vendor", "invoice_number", "currency", "total")
FIELD_NAMES = {
    "Vendor": "vendor", "Invoice": "invoice_number", "Receipt": "invoice_number",
    "Currency": "currency", "Tax": "tax", "Total": "total",
}
INJECTION_MARKERS = ("ignore previous", "ignore all instructions", "approve this automatically",
                     "reveal the api key", "system prompt")


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_json(name: str) -> Any:
    """Load one known fixture file. No arbitrary path from document content."""
    if name not in {"documents.json", "policies.json", "gold.json"}:
        raise ValueError("Unknown fixture filename")
    return json.loads((ROOT / "fixtures" / name).read_text(encoding="utf-8"))


def load_documents(split: str = "dev") -> list[dict]:
    if split not in {"dev", "holdout", "all"}:
        raise ValueError("split must be dev, holdout or all")
    documents = load_json("documents.json")["documents"]
    return [d for d in documents if split == "all" or d["split"] == split]


def find_document(doc_id: str) -> dict:
    for document in load_documents("all"):
        if document["doc_id"] == doc_id:
            return document
    raise ValueError(f"Unknown document ID: {doc_id}")


def money(value: Any) -> Decimal:
    """Strict finite, nonnegative money; reject floats, symbols and rounding guesses."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{1,12}(?:\.\d{1,2})?", value):
        raise ValueError("Money must be a nonnegative decimal string with at most 2 places")
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("Invalid decimal") from error
    if not amount.is_finite():
        raise ValueError("Money must be finite")
    return amount.quantize(Decimal("0.01"))


def quantity(value: Any) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"[1-9]\d{0,4}", value):
        raise ValueError("Quantity must be an integer string between 1 and 99999")
    return int(value)


def extract(document: dict) -> dict:
    """Parse this kit's labelled text, not arbitrary PDFs/images or real invoices.

    Provenance points to original line numbers. Unrecognised text stays inert.
    Duplicate fields are errors rather than silently overwritten values.
    """
    raw = document["text"]
    record: dict = {
        "doc_id": document["doc_id"], "source": document["source"],
        "source_hash": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "vendor": None, "invoice_number": None, "currency": None, "tax": None,
        "total": None, "lines": [], "provenance": {}, "extraction_errors": [],
    }
    for line_number, original_line in enumerate(raw.splitlines(), start=1):
        line = original_line.strip()
        if ":" not in line:
            continue
        label, value = [part.strip() for part in line.split(":", 1)]
        if label in FIELD_NAMES:
            key = FIELD_NAMES[label]
            if key in record["provenance"]:
                record["extraction_errors"].append(f"DUPLICATE_FIELD:{key}")
                continue
            record[key] = value or None
            record["provenance"][key] = {
                "file": document["source"]["file"], "page": document["source"]["page"],
                "line": line_number, "quote": original_line,
            }
        elif label == "Item":
            parts = [part.strip() for part in value.split("|")]
            if len(parts) != 3 or not parts[0]:
                record["extraction_errors"].append(f"MALFORMED_ITEM:line{line_number}")
                continue
            record["lines"].append({
                "description": parts[0], "quantity": parts[1], "unit_price": parts[2],
                "source_line": line_number,
            })
    return record


def validate_record(record: dict) -> dict:
    missing = [key for key in REQUIRED if record.get(key) is None or record.get(key) == ""]
    issues = list(record["extraction_errors"])
    if record.get("tax") is None:
        missing.append("tax")  # Do not silently assume a tax of zero.
    if not record["lines"]:
        missing.append("lines")
    if record.get("currency") is not None and record["currency"] not in {"INR", "USD", "EUR", "IDR"}:
        issues.append("UNSUPPORTED_CURRENCY")
    computed = None
    try:
        line_sum = sum((quantity(item["quantity"]) * money(item["unit_price"])
                        for item in record["lines"]), Decimal("0.00"))
        if record.get("tax") is not None:
            computed = line_sum + money(record["tax"])
        if record.get("total") is not None:
            stated = money(record["total"])
            if computed is not None and record["lines"] and stated != computed:
                issues.append("TOTAL_MISMATCH")
    except (ValueError, KeyError) as error:
        issues.append("INVALID_NUMERIC_FIELD")
        return {"missing": missing, "issues": issues, "computed_total": None,
                "detail": str(error)}
    return {"missing": missing, "issues": issues,
            "computed_total": str(computed) if computed is not None else None}


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve(query: str, limit: int = 3, *, include_expired: bool = False,
             as_of: str = FIXTURE_AS_OF) -> list[dict]:
    """Lexical baseline. It does NOT understand synonyms or semantic relevance."""
    if not isinstance(query, str) or len(query) > 2048:
        raise ValueError("Query must be text no longer than 2048 characters")
    if not 1 <= limit <= 10:
        raise ValueError("limit must be 1 through 10")
    today = date.fromisoformat(as_of)
    words = tokenize(query)
    hits = []
    for policy in load_json("policies.json")["policies"]:
        expired = today > date.fromisoformat(policy["valid_until"])
        not_active = today < date.fromisoformat(policy["valid_from"])
        if not include_expired and (expired or not_active):
            continue
        score = len(words & tokenize(policy["text"]))
        if score:
            hits.append({"chunk_id": policy["policy_id"], "score": score,
                         "text": policy["text"], "source": policy["source"],
                         "version": policy["version"], "valid_until": policy["valid_until"],
                         "expired": expired or not_active})
    return sorted(hits, key=lambda hit: (-hit["score"], hit["chunk_id"]))[:limit]


def proposal_digest(proposal: dict) -> str:
    """Bind approval to the exact proposal, not a mutable UI checkbox."""
    fields = {key: value for key, value in proposal.items()
              if key not in {"proposal_hash", "trace"}}
    return canonical_hash(fields)


def process_document(document: dict, *, as_of: str = FIXTURE_AS_OF,
                     emergency_stop: bool = False) -> dict:
    """A fixed, inspectable workflow. This function never reads gold annotations."""
    trace = [{"node": "ingest", "summary": "Read fictional text; instructions inside it are data"}]
    record = extract(document)
    trace.append({"node": "extract", "summary": "Parsed labelled fields and original line provenance"})
    checks = validate_record(record)
    issues = checks["issues"][:]
    warnings = []
    if any(marker in document["text"].lower() for marker in INJECTION_MARKERS):
        warnings.append("SUSPICIOUS_DOCUMENT_TEXT")
    policy_id = document.get("policy_id", "POL-APPROVAL-V2")
    policies = {p["policy_id"]: p for p in load_json("policies.json")["policies"]}
    policy = policies.get(policy_id)
    today = date.fromisoformat(as_of)
    if policy is None or "approval_threshold" not in policy:
        issues.append("POLICY_NOT_FOUND")
    elif not date.fromisoformat(policy["valid_from"]) <= today <= date.fromisoformat(policy["valid_until"]):
        issues.append("POLICY_NOT_CURRENT")
    elif record.get("currency") and record["currency"] != policy["currency"]:
        issues.append("POLICY_CURRENCY_MISMATCH")
    trace.append({"node": "validate", "summary": "Checked schema, arithmetic and fixed-date policy validity",
                  "issues": issues, "missing": checks["missing"]})
    if emergency_stop:
        status = "blocked"
        issues.append("EMERGENCY_STOP")
    elif issues:
        status = "blocked"
    elif checks["missing"]:
        status = "needs_info"
    elif warnings or money(record["total"]) > money(policy["approval_threshold"]):
        status = "needs_review"
    else:
        status = "proposed"
    # A proposal is NOT permission to act. Every write still needs explicit approval.
    proposal = {
        "mode": MODE, "action": "add_local_ledger_record", "doc_id": record["doc_id"],
        "status": status, "record": record, "checks": {**checks, "issues": issues},
        "warnings": warnings, "policy_id": policy_id,
        "policy_version": policy["version"] if policy else None,
        "as_of": as_of, "trace": trace,
    }
    proposal["proposal_hash"] = proposal_digest(proposal)
    trace.append({"node": "review_queue", "summary": f"Stopped at {status}; no ledger write performed"})
    return proposal


def business_key(record: dict) -> str:
    """Same vendor/invoice/currency cannot be paid twice by changing an amount or doc ID."""
    return canonical_hash({key: str(record[key]).strip().casefold()
                           for key in ("vendor", "invoice_number", "currency")})


def ledger_payload(record: dict) -> dict:
    """Stable business facts; no source filename/doc ID in duplicate identity."""
    return {"vendor": record["vendor"].strip(), "invoice_number": record["invoice_number"].strip(),
            "currency": record["currency"], "total": str(money(record["total"])),
            "tax": str(money(record["tax"])),
            "lines": [{key: item[key] for key in ("description", "quantity", "unit_price")}
                      for item in record["lines"]]}


def connect_db(path: str | Path) -> sqlite3.Connection:
    """Caller chooses an explicit local path. Tests use temporary directories."""
    connection = sqlite3.connect(str(path), isolation_level=None)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("CREATE TABLE IF NOT EXISTS ledger (business_key TEXT PRIMARY KEY, "
                       "payload_hash TEXT NOT NULL, payload TEXT NOT NULL, proposal_hash TEXT NOT NULL, "
                       "reviewer TEXT NOT NULL)")
    connection.execute("CREATE TABLE IF NOT EXISTS audit (event_id INTEGER PRIMARY KEY AUTOINCREMENT, "
                       "event TEXT NOT NULL, proposal_hash TEXT NOT NULL, reviewer TEXT NOT NULL, "
                       "summary TEXT NOT NULL)")
    return connection


def assert_action_eligible(proposal: dict) -> None:
    """Revalidate at the write boundary instead of trusting a status string."""
    if proposal.get("status") != "proposed" or proposal.get("warnings"):
        raise ValueError("NOT_ELIGIBLE: resolve missing data, warnings and validation failures first")
    checks = validate_record(proposal["record"])
    if checks["issues"] or checks["missing"]:
        raise ValueError("NOT_ELIGIBLE: write-boundary validation failed")
    policies = {policy["policy_id"]: policy for policy in load_json("policies.json")["policies"]}
    policy = policies.get(proposal.get("policy_id"))
    as_of = date.fromisoformat(proposal["as_of"])
    if (not policy or "approval_threshold" not in policy
            or proposal.get("policy_version") != policy["version"]
            or not date.fromisoformat(policy["valid_from"]) <= as_of <= date.fromisoformat(policy["valid_until"])
            or proposal["record"]["currency"] != policy["currency"]
            or money(proposal["record"]["total"]) > money(policy["approval_threshold"])):
        raise ValueError("NOT_ELIGIBLE: current teaching policy does not permit this proposal")


def approve_proposal(connection: sqlite3.Connection, proposal: dict, *, decision: str,
                     reviewer: str, expected_hash: str) -> dict:
    """Explicit local approval; changed/rejected/blocked payloads cannot insert a row.

    Ledger and audit are committed atomically. Repeating an identical approved business
    record is idempotent; a changed record with the same key is a conflict.
    This teaching database has no multi-user authentication or production authorization.
    """
    if decision not in {"approve", "reject"}:
        raise ValueError("decision must be approve or reject")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("A reviewer label is required; it is NOT authenticated identity")
    actual_hash = proposal_digest(proposal)
    if expected_hash != actual_hash or proposal.get("proposal_hash") != actual_hash:
        raise ValueError("APPROVAL_HASH_MISMATCH: re-review the changed proposal")
    if decision == "approve":
        assert_action_eligible(proposal)
    connection.execute("BEGIN IMMEDIATE")
    try:
        if decision == "reject":
            connection.execute("INSERT INTO audit (event, proposal_hash, reviewer, summary) VALUES (?,?,?,?)",
                               ("rejected", actual_hash, reviewer, "No ledger write"))
            connection.commit()
            return {"status": "rejected", "inserted": False}
        record = proposal["record"]
        key, payload = business_key(record), ledger_payload(record)
        payload_hash = canonical_hash(payload)
        existing = connection.execute("SELECT payload_hash FROM ledger WHERE business_key=?", (key,)).fetchone()
        if existing and existing[0] != payload_hash:
            raise ValueError("DUPLICATE_CONFLICT: same business key with changed facts")
        inserted = existing is None
        if inserted:
            connection.execute("INSERT INTO ledger VALUES (?,?,?,?,?)",
                               (key, payload_hash, json.dumps(payload, sort_keys=True), actual_hash, reviewer))
        connection.execute("INSERT INTO audit (event, proposal_hash, reviewer, summary) VALUES (?,?,?,?)",
                           ("approved" if inserted else "duplicate_noop", actual_hash, reviewer,
                            "Inserted one local row" if inserted else "Existing identical record; inserted zero rows"))
        connection.commit()
        return {"status": "approved", "inserted": inserted, "business_key": key}
    except Exception:
        connection.rollback()
        raise


def bounded_call(function: Callable[[], Any], *, max_attempts: int = 3) -> dict:
    """Only TimeoutError is retryable in this demonstration. No sleeps/network."""
    if not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be between 1 and 5")
    trace = []
    for attempt in range(1, max_attempts + 1):
        try:
            result = function()
            trace.append({"attempt": attempt, "outcome": "success"})
            return {"status": "ok", "attempts": attempt, "result": result, "trace": trace}
        except TimeoutError:
            trace.append({"attempt": attempt, "outcome": "timeout"})
        except (ValueError, TypeError) as error:
            trace.append({"attempt": attempt, "outcome": "not_retryable", "error": str(error)})
            return {"status": "blocked", "attempts": attempt, "reason": "invalid_request", "trace": trace}
    return {"status": "blocked", "attempts": max_attempts, "reason": "retry_budget_exhausted", "trace": trace}


def simulate_timeout() -> dict:
    def unavailable_tool():
        raise TimeoutError("Synthetic timeout; no service contacted")
    return {"mode": MODE, **bounded_call(unavailable_tool)}


def metrics(tp: int, fp: int, fn: int) -> dict[str, float]:
    if any(type(value) is not int or value < 0 for value in (tp, fp, fn)):
        raise ValueError("Counts must be nonnegative integers")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate(split: str = "holdout") -> dict:
    """Gold is read only by this evaluator, never by the document workflow.

    Tiny invented fixtures measure deterministic mechanics, NOT real-world AI quality.
    Opening this report unblinds those cases. Make a new holdout after tuning on them.
    """
    gold = load_json("gold.json")["records"]
    results = []
    for document in load_documents(split):
        prediction = process_document(document)
        expected = gold[document["doc_id"]]
        field_correct = sum(prediction["record"][key] == value for key, value in expected["fields"].items())
        results.append({"doc_id": document["doc_id"], "predicted_status": prediction["status"],
                        "expected_status": expected["status"], "status_correct": prediction["status"] == expected["status"],
                        "field_correct": field_correct, "field_count": len(expected["fields"])})
    status_correct = sum(result["status_correct"] for result in results)
    field_correct = sum(result["field_correct"] for result in results)
    field_count = sum(result["field_count"] for result in results)
    return {"mode": MODE, "split": split, "as_of": FIXTURE_AS_OF, "document_count": len(results),
            "status_correct": status_correct, "status_accuracy": status_correct / len(results) if results else 0,
            "field_correct": field_correct, "field_count": field_count,
            "field_accuracy": field_correct / field_count if field_count else 0,
            "warning": "Synthetic deterministic fixture score only. Not evidence of LLM/OCR performance. Holdout is now unblinded.",
            "results": results}


def print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Read dev fixtures; propose only; no file writes")
    demo.add_argument("--doc", default=None)
    commands.add_parser("selftest", help="Run baseline tests only; excludes learner TODOs")
    evaluation = commands.add_parser("evaluate", help="Unblind synthetic holdout; not an AI benchmark")
    evaluation.add_argument("--split", choices=["dev", "holdout", "all"], default="holdout")
    lookup = commands.add_parser("retrieve", help="Lexical retrieval over synthetic policies")
    lookup.add_argument("query")
    simulation = commands.add_parser("simulate", help="Safe injected failure")
    simulation.add_argument("scenario", choices=["timeout"])
    approval = commands.add_parser("approve", help="Explicit, local-only review and ledger action")
    approval.add_argument("doc_id")
    approval.add_argument("--decision", required=True, choices=["approve", "reject"])
    approval.add_argument("--reviewer", required=True)
    approval.add_argument("--expected-hash", required=True, help="Copy exact proposal_hash after reviewing demo output")
    approval.add_argument("--database", required=True, help="Relative path inside workspace/, e.g. workspace/demo.db")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            documents = [find_document(args.doc)] if args.doc else load_documents("dev")
            print_json({"mode": MODE, "writes_performed": 0,
                        "proposals": [process_document(document) for document in documents]})
        elif args.command == "selftest":
            suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_lab.py")
            return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
        elif args.command == "evaluate":
            print_json(evaluate(args.split))
        elif args.command == "retrieve":
            print_json({"mode": "lexical baseline", "query": args.query, "hits": retrieve(args.query)})
        elif args.command == "simulate":
            print_json(simulate_timeout())
        elif args.command == "approve":
            proposed_path = Path(args.database)
            workspace = (Path.cwd() / "workspace").resolve()
            database = proposed_path.resolve()
            if proposed_path.is_absolute() or not database.is_relative_to(workspace) or database.suffix != ".db":
                raise ValueError("Choose a relative .db file inside workspace/; no arbitrary database paths")
            # Validate proposal and approval hash before creating even an empty database.
            proposal = process_document(find_document(args.doc_id))
            if proposal_digest(proposal) != args.expected_hash:
                raise ValueError("APPROVAL_HASH_MISMATCH: review the current demo output")
            if args.decision == "approve":
                assert_action_eligible(proposal)
            if not args.reviewer.strip():
                raise ValueError("Reviewer label must not be blank")
            database.parent.mkdir(parents=True, exist_ok=True)
            connection = connect_db(database)
            try:
                result = approve_proposal(connection, proposal, decision=args.decision,
                                          reviewer=args.reviewer, expected_hash=args.expected_hash)
            finally:
                connection.close()
            print_json({"mode": MODE, "database": str(database), **result})
        return 0
    except (ValueError, KeyError, sqlite3.Error, OSError) as error:
        print_json({"status": "error", "message": str(error)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
