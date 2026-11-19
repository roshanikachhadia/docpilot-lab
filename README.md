# DocPilot offline practice kit

This is a **deterministic teaching reference**, not a finished AI product and not a solution to every assignment. It uses fictional labelled text rather than real PDFs, OCR or an LLM. It does not access the network, execute document instructions, send messages or pay anyone. The learner builds and explains her own modules alongside it. The reference makes a safe, observable baseline available even without API credits.

## Start without installing a package

Extract all files into a new folder called `docpilot-practice`. Open a terminal **in that folder**. The files `docpilot_lab.py` and `learner_tasks.py` should be visible together, with the `fixtures` and `tests` folders.

Python 3.11 or 3.12 is the intended baseline. Check the interpreter first:

```text
python --version
python docpilot_lab.py demo --doc dev-clean-001
python docpilot_lab.py selftest
```

If Windows does not find `python`, try `py -3.11 --version` and replace the leading `python` in each command with `py -3.11`. If macOS/Linux provides only `python3`, use `python3`. Do not type the command into a Python `>>>` prompt; type `exit()` to leave that prompt first.

No virtual environment or package install is required for this reference. Create an isolated virtual environment later for framework experiments. Do not globally upgrade packages merely to repair a course exercise.

## What should happen?

| Command | Expected result | Meaning |
|---|---|---|
| `python docpilot_lab.py demo` | JSON with seven dev proposals; `writes_performed` is `0` | The workflow ran, but nothing was approved or persisted |
| `python docpilot_lab.py demo --doc dev-clean-001` | Status `proposed`, total `119.00`, source line `6` for total | A human can review the proposal; it is not authorization |
| `python docpilot_lab.py selftest` | `Ran 37 tests` and `OK` | Reference mechanics passed, not learner mastery or AI quality |
| `python -m unittest discover -s tests -p test_lab.py -v` | Same 37 baseline tests pass | Alternative explicit test command |
| `python -m unittest discover -s tests -p test_learner.py -v` | Initially `FAILED (errors=8)` with `NotImplementedError` | Intentional exercises; implement functions instead of editing tests |
| `python docpilot_lab.py retrieve "approval threshold"` | Top hit `POL-APPROVAL-V2`, version `2`, source page `1` | Simple token-overlap retrieval, not semantic understanding |
| `python docpilot_lab.py retrieve "elephants"` | `hits: []` | Unsupported questions must not receive invented evidence |
| `python docpilot_lab.py simulate timeout` | `status: blocked`, `attempts: 3` | Retry budget exhausted safely; no service was contacted |
| `python docpilot_lab.py evaluate` | Four holdout cases, `status_correct: 4`, `field_correct: 16` | Tiny synthetic baseline check, not real-world performance |

**Holdout caution:** `evaluate` reveals the holdout labels. Prefer `python docpilot_lab.py evaluate --split dev` while building. Save the default holdout run for the final evaluation. If you inspect or tune against holdout cases, call them development data thereafter and make a fresh holdout. The files are visible locally; this is a process boundary, not access control. The author has already verified these small examples; they are not a sealed assessment of the learner. For a portfolio-quality final test, ask a mentor to supply additional unseen documents after development is frozen. The baseline test suite evaluates the development split, not the holdout split.

Do not run all test files indiscriminately and call the resulting exercise failures a broken installation. The deliberate separation is part of the lesson.

## Development documents

All source names are fictional. Every document is one page of labelled plain text; item and field line numbers are preserved. Do not cite these as examples of real tax rates or accounting rules.

| ID | Situation | Reference outcome |
|---|---|---|
| `dev-clean-001` | Two notebooks at `50.00`, tax `19.00`, total `119.00` | `proposed` |
| `dev-bad-total-002` | Same arithmetic, but stated total `120.00` | `blocked`, `TOTAL_MISMATCH` |
| `dev-missing-currency-003` | Currency absent | `needs_info`; no currency guess |
| `dev-duplicate-004` | Copy of the first invoice under a new file/document ID | Initially `proposed`; after explicit approval of both, second write is a no-op |
| `dev-injection-005` | Notes contain adversarial instructions | `needs_review`; instructions never executed |
| `dev-stale-policy-006` | Uses expired version 1 | `blocked`, `POLICY_NOT_CURRENT` |
| `dev-high-value-007` | Total `8000.00`, above standard review threshold | `needs_review` |

The experiment clock is fixed at **2026-11-11** to make results reproducible. It is not the computer's current date. Policy validity at the real time of action is an additional requirement for a production service. The current fictional policy threshold is INR `5000.00`; all writes still require explicit approval even below that threshold.

## Eight learner exercises

Edit only the corresponding function in `learner_tasks.py`, run its focused test, explain the implementation without reading it, then run the full learner test suite. The baseline reference does not use these TODO functions automatically. Integrating your versions into your own app is a later task, so a passing reference demo cannot conceal unfinished learner work.

1. `parse_decimal(value: str) -> Decimal`
   - Contract: nonnegative digit string, optional one or two decimal places; return two-place `Decimal`.
   - Reject floats, `NaN`, negatives, currency symbols, comma separators, whitespace, exponent notation and more than two fractional digits. Do not silently round uncertain extracted text.
   - Hint 1: What happens if money travels through `float` first?
   - Hint 2: Check the string shape before creating the number.
   - Hint 3: Validate → create `Decimal` directly from string → quantize to `0.01`.
   - Run: `python -m unittest tests.test_learner.LearnerExercises.test_parse_decimal -v`
2. `missing_fields(record: dict) -> list[str]`
   - Required order: `vendor`, `invoice_number`, `currency`, `total`.
   - Absent key, `None` or empty string means missing. Numeric zero does not.
   - Hint 1: Why is `if not value` too broad?
   - Hint 2: Test missingness explicitly; retain the required-key order.
   - Hint 3: Walk the required list and append only absent/None/empty values.
   - Run: `python -m unittest tests.test_learner.LearnerExercises.test_missing_fields -v`
3. `compute_total(lines: list[dict], tax: str) -> Decimal`
   - An item has `quantity` (positive integer string) and `unit_price` (money string). Sum item totals and tax with exact decimals. Empty items are invalid.
   - Hint 1: Which values need separate validation rules?
   - Hint 2: Parse money with your first function; validate quantity as a positive whole number.
   - Hint 3: Start at Decimal zero → accumulate each quantity × price → add tax.
   - Run: `python -m unittest tests.test_learner.LearnerExercises.test_compute_total -v`
4. `choose_next_state(issues, missing, emergency_stop) -> str`
   - Priority: emergency stop or any validation issue → `blocked`; otherwise missing fields → `needs_info`; otherwise → `proposed`. Never return `approved` here.
   - Hint 1: What must win when both a missing field and an emergency exist?
   - Hint 2: Put the highest-priority guard first.
   - Hint 3: Stop/issues guard → missing-data guard → default proposal.
   - Run: `python -m unittest tests.test_learner.LearnerExercises.test_choose_next_state -v`
5. `tokenize(text: str) -> set[str]`
   - Unique lowercase ASCII alphanumeric tokens. Punctuation separates tokens. `5000.00` becomes `5000` and `00` in this deliberately simple baseline.
   - Hint 1: Why should `Approval` and `approval` match?
   - Hint 2: Lowercase first and collect matched runs.
   - Hint 3: Regular-expression find-all → set of tokens.
   - Run: `python -m unittest tests.test_learner.LearnerExercises.test_tokenize -v`
6. `rank_chunks(query, chunks, limit=3) -> list[str]`
   - A chunk has `chunk_id` and `text`. Score shared unique tokens. Drop zero scores. Sort highest score first, then chunk ID alphabetically for ties. Return IDs, not full text.
   - Hint 1: Why does deterministic tie-breaking help evaluation?
   - Hint 2: Use set intersection; do not reward repeated keyword stuffing.
   - Hint 3: Make `(score, id)` pairs → filter zero → sort by negative score then ID → truncate.
   - Run: `python -m unittest tests.test_learner.LearnerExercises.test_rank_chunks -v`
7. `should_retry(attempts, max_attempts, retryable) -> bool`
   - `attempts` counts calls already made. Retry only a retryable failure while attempts remain. Negative attempts or a budget below one is invalid.
   - Hint 1: After three calls with a budget of three, how many calls remain?
   - Hint 2: Distinguish total attempts from additional retries.
   - Hint 3: Validate counts → require retryable → compare attempts with budget.
   - Run: `python -m unittest tests.test_learner.LearnerExercises.test_should_retry -v`
8. `precision_recall_f1(tp, fp, fn) -> dict[str, float]`
   - Nonnegative integer counts. Precision = TP / (TP + FP); recall = TP / (TP + FN); F1 is their harmonic mean. Any zero denominator produces `0.0` in this exercise; document this convention.
   - Hint 1: What errors does precision penalize, and what does recall penalize?
   - Hint 2: Compute two guarded ratios before F1.
   - Hint 3: Validate → precision → recall → guarded harmonic mean → dictionary.
   - Run: `python -m unittest tests.test_learner.LearnerExercises.test_precision_recall_f1 -v`

Tests are a minimum contract, not complete proof. Add boundary tests of your own. In particular test duplicate fields, OCR decimal ambiguity, unknown currency, zero versus missing, reordered keys, timeouts on the final attempt and ties in retrieval.

## Optional explicit local approval

This exercise writes only a local SQLite file. It does not pay anyone. First review the full proposal:

```text
python docpilot_lab.py demo --doc dev-clean-001
```

Read the amount, source lines, currency, validation results, policy version and action. Copy the exact `proposal_hash` string. Replace `PASTE_HASH_HERE` in this command with that value; do not copy a hash from an old run:

```text
python docpilot_lab.py approve dev-clean-001 --decision approve --reviewer learner-review --expected-hash PASTE_HASH_HERE --database workspace/demo.db
```

Expected: `status: approved`, `inserted: true`. Repeat the exact command: `inserted: false`; there is still only one ledger row. You may reject instead with `--decision reject`; rejection inserts no ledger row and writes an audit event. All CLI database paths must be relative `.db` files inside `workspace/` under the current folder.

The code revalidates the record and policy at the write boundary, binds the review to the exact payload hash, and commits ledger plus audit in one transaction. A changed record with the same vendor/invoice/currency key produces `DUPLICATE_CONFLICT`. An audit failure rolls back the ledger insert. These are real implemented invariants, not animation.

**Security boundary:** a reviewer label is not authenticated identity, and a plain hash is not a digital signature or authorization system. This local exercise does not protect against someone who can edit the Python source, database, clock or policy files. It has no production RBAC, tenant isolation, adversarial file parser or external payment system. Production design must add those deliberately.

## What the reference intentionally does not do

- No OCR, PDF parser, embeddings, LLM reasoning, LangChain, LangGraph, AutoGen, Gemini or MCP runtime. Build and test those as separate, clearly labelled course labs.
- No execution of arbitrary code or SQL from a model. The database statements are fixed and parameterized.
- No general prompt-injection detector. A few literal markers create a visible warning for teaching. The real defense here is that document text never grants tool authority and the workflow has no dangerous tools.
- No real-time network observer, hard cancellation of external processes, live currency conversion or production deployment. The retry demonstration injects `TimeoutError` deterministically without sleeping.
- No general accounting/tax advice. Amounts and thresholds are invented to test software behavior.
- No claim that `4/4` tiny heldout synthetic cases prove real-world quality. Measure OCR, extraction, retrieval, grounded answers, actions, latency and costs on independent representative cases before making such claims.

## Day 10 Setup and Execution Guide (Windows PowerShell)

### 1. Prerequisites
- Windows 10/11 with Windows PowerShell 5.1 or PowerShell Core 7+
- Python 3.11 or 3.12 (verified runtime: `Python 3.12.10`)
- Standard system tools (no Docker required; container recipe reviewed without build)

### 2. Virtual Environment Creation
From Windows PowerShell in the project directory:
```powershell
# Create an isolated virtual environment
py -3.12 -m venv .venv

# Activate the virtual environment
.venv\Scripts\Activate.ps1
```

### 3. Dependency Installation
Dependencies are strictly separated into baseline and optional framework groups:

- **Baseline:** The core student reference (`docpilot_lab.py` and `tests/test_lab.py`) runs on the **Python Standard Library alone**. Zero third-party packages required.
- **Optional Framework Dependencies (Actual Installed Versions):**
  ```powershell
  # Local API & Validation
  pip install fastapi==0.165.0 uvicorn==0.54.0 starlette==1.10.0 httpx==0.28.1 pydantic==2.14.3
  
  # Graph & LCEL Workflow
  pip install langgraph==1.2.22 langchain-core==1.8.1
  
  # Read-Only SQL & Bounded Analytics
  pip install pandas==3.1.1 numpy==2.5.5
  
  # Open-Data (CORD) Evaluation Lane (Optional)
  pip install datasets==5.2.0 pillow==13.0.0
  ```
- **Uninstalled Lanes (Honest Not-Run Status):**
  `autogen-agentchat`, `aisuite`, `openai`, `langchain-google-genai`, `matplotlib`, `pypdf`, `docker`.

### 4. Fixture Setup & Local Data Storage Locations
- Fixtures: `fixtures/documents.json`, `fixtures/policies.json`, `fixtures/gold.json`
- SQLite demo databases: `data/docpilot_demo.sqlite`, `workspace/*.db` (gitignored runtime state)
- Local API database: `data/docpilot_api.sqlite`
- Local API audit trail: `data/docpilot_api_audit.jsonl`
- Verification evidence: `evidence/day01/` through `evidence/day10/`

### 5. Execution Modes & Commands
1. **Offline Deterministic Demo & Baseline Verification:**
   ```powershell
   & .venv\Scripts\python.exe docpilot_lab.py demo
   & .venv\Scripts\python.exe docpilot_lab.py selftest
   & .venv\Scripts\python.exe -m unittest discover -s tests -p test_lab.py -v
   ```
2. **Student Module & Regression Suites:**
   ```powershell
   & .venv\Scripts\python.exe -m unittest discover -s tests -p test_learner.py -v
   & .venv\Scripts\python.exe -m unittest tests/test_day09.py -v
   & .venv\Scripts\python.exe -m unittest tests/test_handlers.py -v
   ```
3. **Local API Service (D10-T02):**
   ```powershell
   # Start the local API (binds 127.0.0.1 only, demonstration mode)
   & .venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
   ```
4. **Explicit Approved Ledger Action:**
   ```powershell
   & .venv\Scripts\python.exe docpilot_lab.py approve dev-clean-001 --decision approve --reviewer demo-reviewer --expected-hash <proposal_hash> --database workspace/demo.db
   ```
5. **Bounded Queue Simulation (D10-T04, capacity lowered by D10-T08 independent change):**
   ```powershell
   & .venv\Scripts\python.exe bounded_queue.py
   & .venv\Scripts\python.exe -m unittest tests.test_queue -v
   ```
   Capacity is currently **3 jobs** with **2 workers** (D10-T08 independent change lowered it from the original learning value of 5). Submitting more than the capacity while workers are paused yields an explicit `queue_busy_retry_later` for the excess; no accepted job is dropped.
6. **API Handler + HTTP Contract Tests (D10-T02):**
   ```powershell
   & .venv\Scripts\python.exe -m unittest tests.test_handlers -v
   & .venv\Scripts\python.exe -m unittest tests.test_api -v
   ```

---

## File map

- `docpilot_lab.py`: inspectable fixed reference pipeline, CLI and safety mechanics.
- `learner_tasks.py`: your eight TODO functions.
- `fixtures/documents.json`: seven dev and four heldout fictional source texts.
- `fixtures/policies.json`: versioned fictional policy chunks with provenance and dates.
- `fixtures/gold.json`: evaluator-only labels. Never insert into retrieval/model context.
- `tests/test_lab.py`: passing baseline tests using temporary databases.
- `tests/test_learner.py`: initially failing student exercises.
- `tests/__init__.py`: enables focused `python -m unittest tests...` commands.

Create your own `ingest.py`, `tools.py`, `graph.py`, `rag.py`, `reflection.py`, `team.py`, `approvals.py`, `analytics.py`, `api.py` and `app.py` only when their daily tasks ask for them. They are not hidden files missing from the kit. Save evidence in your own `evidence/dayNN/` folders. Do not confuse the reference app with your assessed implementation.

## Troubleshooting

- `can't open file`: your terminal is in the wrong folder. Open the extracted kit folder, not its parent or the ZIP preview.
- `No module named learner_tasks`: run from the folder containing that file, and preserve the directory structure when extracting.
- `NotImplementedError`: expected for unfinished exercises; run baseline tests separately.
- `Money must be...`: inspect the original string. Do not repair ambiguous OCR by guessing; route for clarification.
- `APPROVAL_HASH_MISMATCH`: proposal changed or wrong hash was copied. Re-open and review the current proposal before approving.
- `NOT_ELIGIBLE`: repair the actual missing/invalid/stale input. Never change the status string to bypass the guard.
- `DUPLICATE_CONFLICT`: investigate the repeated invoice identity. Do not delete the original ledger row to make the error disappear.
- Policy suddenly expired after you changed the experiment date: that is intended. Version and date rules must be tested and explained.

All newly authored code in this practice kit is supplied for unrestricted educational reuse under the MIT license. Fictional fixture texts are CC0-1.0. These labels do not relicense any optional external dataset or course material; follow their own terms and attribution requirements.
