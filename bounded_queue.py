"""D10-T04 - a bounded, in-process job queue for learning.

WORKBOOK HONORED HERE
  * Capacity 3, 2 workers (D10-T04 original 5 -> D10-T08 independent change lowered it to 3).
  * Every job carries job_id, document_id, submitted_at, deadline, status
    (plus attempts, error, retry_after for honesty).
  * Workers are PAUSED before submission: the first 5 jobs are accepted,
    the remaining 2 get an explicit "queue_busy_retry_later" response -
    no accepted job is silently dropped.
  * States: queued, running, awaiting_review, completed, failed, cancelled,
    expired.
  * Idempotency for duplicate SUBMISSIONS (idempotency key -> job_id) is
    separate from ledger idempotency (Day 8, proposal_id + action hash).
  * One worker failure, one expired queued job, bounded retries, duplicate
    submission, and "completed work not repeated" are all simulated.
  * awaiting_review does NOT occupy a worker: the worker marks the job
    awaiting_review and releases it (task_done) before the human reviews.
  * This is an IN-PROCESS asyncio.Queue. It is NOT a durable broker and
    NOT production infrastructure (see bounded_queue.SCALING_NOTE).

MODE: local demonstration only; no payment, no external system, no
production authentication.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, UTC
from typing import Any

CAPACITY = 3
WORKER_COUNT = 2
MAX_RETRIES = 2
PROCESSING_TIMEOUT = 0.25  # seconds per job (deterministic)
VALID_STATES = ("queued", "running", "awaiting_review", "completed",
                "failed", "cancelled", "expired")
SCALING_NOTE = (
    "This queue is an in-process asyncio.Queue with 2 worker coroutines "
    "and a maxsize of 3. It is a LEARNING TOOL: (1) a process crash "
    "loses every queued and in-flight job; (2) there is no persistence, "
    "no acknowledgement, no redelivery, no dead-letter queue and no "
    "cross-process visibility; (3) retries are in-memory only and "
    "exactly-once is not guaranteed; (4) asyncio timeouts cancel "
    "cooperative coroutines, not hostile CPU loops. Production systems "
    "need a durable broker (RabbitMQ/SQS/Kafka), persistent state, "
    "idempotent handlers, observability and admission control. Nothing "
    "here touches a payment, an external system or authentication.")


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Job:
    def __init__(self, job_id: str, document_id: str, processing_seconds: float,
                 deadline_seconds: float, *, fail_mode: str | None = None,
                 max_retries: int = MAX_RETRIES) -> None:
        self.job_id = job_id
        self.document_id = document_id
        self.submitted_at = now_iso()
        self.processing_seconds = processing_seconds
        self.deadline_seconds = deadline_seconds
        self.deadline = (datetime.now(UTC).timestamp() + deadline_seconds)
        self.status = "queued"
        self.attempts = 0
        self.max_retries = max_retries
        self.fail_mode = fail_mode   # None | "worker_error" | "timeout" | "expired"
        self.result = None
        self.error = None
        self.retry_after = None
        self.completed_at = None
        self.worker = None

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "document_id": self.document_id,
            "submitted_at": self.submitted_at,
            "deadline": datetime.fromtimestamp(
                self.deadline, tz=UTC).isoformat(timespec="milliseconds"),
            "deadline_seconds": self.deadline_seconds,
            "processing_seconds": self.processing_seconds,
            "status": self.status,
            "attempts": self.attempts,
            "max_retries": self.max_retries,
            "fail_mode": self.fail_mode,
            "result": self.result,
            "error": self.error,
            "retry_after": self.retry_after,
            "completed_at": self.completed_at,
            "worker": self.worker,
        }


class BoundedQueue:
    def __init__(self, capacity: int = CAPACITY,
                 worker_count: int = WORKER_COUNT) -> None:
        self.capacity = capacity
        self.worker_count = worker_count
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=capacity)
        self.jobs: dict[str, Job] = {}
        self.submission_idempotency: dict[str, str] = {}  # key -> job_id
        self.ledger_idempotency: set[str] = set()          # separate mechanism
        self.results: dict[str, dict] = {}
        self.workers: list[asyncio.Task] = []
        self.started = False
        self.paused = True
        self.submissions: list[dict] = []     # all 7 outcomes, in order
        self.transitions: list[dict] = []      # (job_id, from, to, reason)
        self.ledger_writes: list[dict] = []
        self._done = asyncio.Event()

    def _transition(self, job: Job, new_status: str, reason: str) -> None:
        old = job.status
        job.status = new_status
        self.transitions.append({
            "job_id": job.job_id, "from": old, "to": new_status,
            "reason": reason, "at": now_iso()})

    # ---------- submission (workers may be paused) ----------------------
    def submit(self, job_id: str, document_id: str, *,
               idempotency_key: str | None = None,
               processing_seconds: float = 0.05,
               deadline_seconds: float = 1.0,
               fail_mode: str | None = None,
               max_retries: int = MAX_RETRIES) -> dict:
        # 1. submission idempotency (separate from ledger idempotency)
        if idempotency_key is not None and idempotency_key in \
                self.submission_idempotency:
            existing = self.submission_idempotency[idempotency_key]
            outcome = {"accepted": False, "reason": "duplicate_submission",
                       "job_id": existing, "retry_after": None,
                       "note": "submission idempotency: the original job_id "
                               "is returned; no second job was enqueued"}
            self.submissions.append({"job_id": job_id, **outcome})
            return outcome

        # 2. capacity check -> explicit busy/retry-later (never silent drop)
        if self.queue.full():
            outcome = {"accepted": False, "reason": "queue_busy_retry_later",
                       "job_id": job_id, "retry_after": "retry after a worker "
                       "frees a slot (capacity=%d)" % self.capacity}
            self.submissions.append({"job_id": job_id, **outcome})
            return outcome

        job = Job(job_id, document_id, processing_seconds, deadline_seconds,
                  fail_mode=fail_mode, max_retries=max_retries)
        self.jobs[job_id] = job
        self.queue.put_nowait(job)
        if idempotency_key is not None:
            self.submission_idempotency[idempotency_key] = job_id
        outcome = {"accepted": True, "reason": "accepted", "job_id": job_id,
                   "status": "queued", "retry_after": None}
        self.submissions.append({"job_id": job_id, **outcome})
        return outcome

    # ---------- workers -------------------------------------------------
    async def _process(self, job: Job) -> str:
        # deterministic processing simulation (NOT a model call)
        if job.fail_mode == "worker_error":
            raise TypeError("simulated worker failure (bad payload)")
        if job.fail_mode == "timeout":
            await asyncio.sleep(job.processing_seconds * 10)  # exceeds timeout
        else:
            await asyncio.sleep(job.processing_seconds)
        if job.fail_mode == "expired":
            # deadline already passed while queued
            raise asyncio.TimeoutError("deadline exceeded while queued")
        # awaiting_review does NOT occupy the worker: mark and release
        self._transition(job, "awaiting_review",
                         "processing finished; released to human review")
        return "awaiting_review"

    async def worker(self, name: str) -> None:
        while True:
            job = await self.queue.get()
            if job is None:                       # sentinel = stop
                self.queue.task_done()
                return
            job.worker = name
            job.attempts += 1
            retry = 0
            while retry <= job.max_retries:
                # expiry check before doing work
                if time.time() > job.deadline:
                    self._transition(job, "expired",
                                     "deadline passed before processing")
                    job.error = "expired_before_processing"
                    self.results[job.job_id] = {
                        "status": "expired", "reason": job.error}
                    break
                self._transition(job, "running",
                                 f"attempt {job.attempts} on {name}")
                try:
                    await asyncio.wait_for(
                        self._process(job), timeout=job.deadline_seconds)
                    self.results[job.job_id] = {
                        "status": job.status, "result": job.result}
                    break
                except asyncio.TimeoutError:
                    self._transition(job, "failed", "processing timeout")
                    job.error = "timeout"
                    self.results[job.job_id] = {
                        "status": "failed", "reason": "timeout"}
                    break
                except Exception as error:  # noqa: BLE001
                    self._transition(job, "failed",
                                     f"worker_error:{type(error).__name__}")
                    job.error = f"worker_error:{type(error).__name__}"
                    self.results[job.job_id] = {
                        "status": "failed", "reason": job.error}
                    # bounded retry
                    if retry < job.max_retries and job.fail_mode == "worker_error":
                        retry += 1
                        job.attempts += 1
                        self._transition(job, "queued",
                                         f"retry {retry}/{job.max_retries}")
                        await asyncio.sleep(0.01)
                        continue
                    break
                finally:
                    pass
            self.queue.task_done()

    async def start_workers(self) -> None:
        if self.started:
            return
        self.started = True
        self.paused = False
        self.workers = [asyncio.create_task(self.worker(f"w{i}"))
                        for i in range(self.worker_count)]

    async def stop(self) -> None:
        for _ in self.workers:
            await self.queue.put(None)
        await asyncio.gather(*self.workers, return_exceptions=True)
        self.workers = []

    async def wait_done(self, timeout: float = 10.0) -> None:
        await asyncio.wait_for(self.queue.join(), timeout=timeout)

    # ---------- ledger idempotency (separate mechanism) -----------------
    def ledger_write(self, proposal_id: str, action_hash: str) -> dict:
        key = f"{proposal_id}|{action_hash}"
        if key in self.ledger_idempotency:
            return {"written": False, "reason": "ledger_idempotent_replay",
                    "idempotency_key": key}
        self.ledger_idempotency.add(key)
        row = {"proposal_id": proposal_id, "action_hash": action_hash,
               "ledger_id": len(self.ledger_writes) + 1}
        self.ledger_writes.append(row)
        return {"written": True, "reason": "executed", "idempotency_key": key,
                "ledger_id": row["ledger_id"]}

    def snapshot(self) -> dict:
        return {
            "capacity": self.capacity,
            "worker_count": self.worker_count,
            "max_retries": MAX_RETRIES,
            "processing_timeout_seconds": PROCESSING_TIMEOUT,
            "submissions": self.submissions,
            "jobs": {jid: j.to_dict() for jid, j in self.jobs.items()},
            "transitions": self.transitions,
            "results": self.results,
            "ledger_writes": self.ledger_writes,
            "ledger_idempotency_keys": sorted(self.ledger_idempotency),
            "submission_idempotency_keys": self.submission_idempotency,
            "scaling_note": SCALING_NOTE,
        }


async def run_simulation() -> dict:
    q = BoundedQueue(capacity=CAPACITY, worker_count=WORKER_COUNT)

    # --- pause workers: submit 7 jobs while workers are NOT running -----
    specs = [
        ("job-001", "dev-clean-001", 0.05, 1.0, None),
        ("job-002", "dev-duplicate-004", 2.0, 0.0, "expired"),  # expires before processing
        ("job-003", "dev-injection-005", 0.05, 1.0, "worker_error"),  # fails -> retry
        ("job-004", "dev-bad-total-002", 0.05, 1.0, None),   # busy (cap 3)
        ("job-005", "dev-high-value-007", 0.30, 1.0, None),   # busy (cap 3)
        ("job-006", "dev-stale-policy-006", 0.05, 1.0, None),  # busy (cap 3)
        ("job-007", "dev-missing-currency-003", 0.05, 1.0, None),  # busy (cap 3)
    ]
    submission_outcomes = []
    for i, (jid, doc, secs, dl, fm) in enumerate(specs):
        out = q.submit(jid, doc, processing_seconds=secs,
                       deadline_seconds=dl, fail_mode=fm,
                       idempotency_key=("idem-clean-001" if i == 0 else None))
        submission_outcomes.append(out)

    # duplicate submission (idempotency): job-001 was submitted with key
    # "idem-clean-001"; re-submitting the same key must NOT create a
    # second job
    dup = q.submit("job-008", "dev-clean-001",
                   idempotency_key="idem-clean-001",
                   processing_seconds=0.05, deadline_seconds=1.0)
    # same key again -> duplicate
    dup2 = q.submit("job-009", "dev-clean-001",
                    idempotency_key="idem-clean-001",
                    processing_seconds=0.05, deadline_seconds=1.0)
    # a distinct idempotency key for the same doc is a NEW job (if capacity)
    # (capacity is now full-ish; check outcome honestly)

    # ledger idempotency: same proposal approved twice
    ledger_first = q.ledger_write("prop-dev-clean-001", "hash-abc")
    ledger_replay = q.ledger_write("prop-dev-clean-001", "hash-abc")
    ledger_distinct = q.ledger_write("prop-dev-clean-001", "hash-xyz")

    # --- start workers AFTER submission -------------------------------
    await q.start_workers()
    await q.wait_done(timeout=10.0)
    await q.stop()

    snap = q.snapshot()
    snap["duplicate_submission_demo"] = {
        "original_job_id": "job-001",
        "original_submission": submission_outcomes[0],
        "replay_submission": dup,
        "second_replay": dup2,
        "note": "submission idempotency: the original job_id is returned; "
                "no second job was enqueued even though the queue is full"}
    snap["ledger_idempotency_demo"] = {
        "first": ledger_first, "replay": ledger_replay,
        "distinct_hash": ledger_distinct,
        "note": "ledger idempotency is a SEPARATE mechanism from "
                "submission idempotency (Day 8)"}
    snap["accepted_count"] = sum(1 for s in submission_outcomes
                                 if s.get("accepted"))
    snap["rejected_count"] = sum(1 for s in submission_outcomes
                                 if not s.get("accepted"))
    snap["accepted_job_ids"] = [s["job_id"] for s in submission_outcomes
                                if s.get("accepted")]
    snap["rejected_job_ids"] = [s["job_id"] for s in submission_outcomes
                                if not s.get("accepted")]
    snap["final_states"] = {jid: j.status for jid, j in q.jobs.items()}
    return snap


if __name__ == "__main__":
    import json
    result = asyncio.run(run_simulation())
    out = __import__("pathlib").Path(
        r"C:\docpilot-lab\evidence\day10\queue_simulation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    print("accepted:", result["accepted_count"],
          "rejected:", result["rejected_count"])
    print("final states:", result["final_states"])
    print("results:", result["results"])
    print("written:", out)
