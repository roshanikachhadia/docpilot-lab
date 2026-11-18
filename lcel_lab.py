"""lcel_lab.py - D03-T05: a plain-Python chain first, LCEL second.

ORDER IS THE EXERCISE:
  1. Ordinary Python functions exist and are TESTED first - the chain's
     logic does not depend on any framework being installed.
  2. Only then is the framework import ATTEMPTED (inside try_lcel). In
     this lab's venv langchain-core is absent, so that section reports
     "not run" with the exact ModuleNotFoundError instead of pretending.

TYPE BOUNDARY of the chain (what flows through each pipe stage):
      string  --normalize_query-->  string  --search_policy-->  list of evidence
  and (when the final stage is attached):
      list of evidence --finalize--> {"query_status": ..., "matches": ...}

THE PIPE IS NOT A SHELL PIPE: `a | b` here is FUNCTION COMPOSITION - the
output of a becomes the input of b. No process, no text stream, no
autonomous agent: just nested calls a(b(x)) written left to right.
"""
from __future__ import annotations

import json

from tools import lookup_policy


# ---------------------------------------------------------------------------
# Stage 1 - ordinary Python: normalize a query
# ---------------------------------------------------------------------------
def normalize_query(text: str) -> str:
    """Return the stripped, lowercase query. Rejects non-str input so a
    contract mismatch (e.g. a dict arriving from an upstream stage) fails
    AT THE BOUNDARY with a clear message instead of being coerced."""
    if not isinstance(text, str):
        raise ValueError(
            f"normalize_query expects a str, got {type(text).__name__}"
        )
    return text.strip().lower()


# ---------------------------------------------------------------------------
# Stage 2 - ordinary Python: keyword policy search via the T01 tool
# ---------------------------------------------------------------------------
def search_policy(query: str) -> list[dict]:
    """Call the lookup_policy tool and return ONLY its evidence list.

    Defined behavior for an empty query: lookup_policy rejects "" with a
    structured invalid_arguments error (an empty query cannot match
    anything), and this function surfaces that as ValueError - the chain
    FAILS FAST rather than returning "no matches", which would fabricate
    a result for a query that was never searched.
    """
    result = lookup_policy(query)
    if result.get("status") == "error":
        raise ValueError(
            f"lookup_policy rejected query {query!r}: {result['message']}"
        )
    return result["evidence"]


# ---------------------------------------------------------------------------
# Stage 3 - ordinary Python: package the result
# ---------------------------------------------------------------------------
def finalize(matches: list[dict]) -> dict:
    """Final packaging: {"query_status": ..., "matches": [...]}.

    query_status is derived from the EVIDENCE LIST only - at this
    boundary an empty query is already impossible (stage 2 rejected it),
    so the two observable statuses are "matches_found" and "no_matches".
    A keyword query with no hits is a real answer (no match), NOT an
    error, and is never padded with guesses.
    """
    if not isinstance(matches, list):
        raise ValueError(
            f"finalize expects a list of evidence, got {type(matches).__name__}"
        )
    return {
        "query_status": "matches_found" if matches else "no_matches",
        "matches": matches,
    }


def run_plain_chain(text: str) -> dict:
    """The whole chain in ordinary Python: compose the three stages."""
    return finalize(search_policy(normalize_query(text)))


# ---------------------------------------------------------------------------
# Framework path - attempted only AFTER the plain chain works
# ---------------------------------------------------------------------------
def try_lcel() -> str | None:
    """Build the LCEL chain if langchain-core is installed; otherwise
    record not-run with the exact blocker. Never claims a test that did
    not happen."""
    try:
        import langchain_core
        from langchain_core.runnables import RunnableLambda
    except ModuleNotFoundError as exc:
        print("LCEL FRAMEWORK PATH: NOT RUN")
        print(f"  blocker: {exc}")
        print("  (langchain-core is not installed in .venv; plain Python "
              "results above are preserved and were not affected)")
        return None

    # --- the required two-stage chain: string -> string -> list ----------
    version = langchain_core.__version__
    print(f"langchain-core installed: {version}")
    chain = RunnableLambda(normalize_query) | RunnableLambda(search_policy)

    plain_reference = search_policy(normalize_query("Approval Threshold"))
    lcel_result = chain.invoke("Approval Threshold")
    assert lcel_result == plain_reference, (
        "LCEL chain result must equal the ordinary Python result"
    )
    print("equality assertion passed: chain.invoke('Approval Threshold') "
          "== plain composition")

    # --- final runnable: list -> {"query_status", "matches"} -------------
    full_chain = chain | RunnableLambda(finalize)
    full_lcel = full_chain.invoke("Approval Threshold")
    assert full_lcel == run_plain_chain("Approval Threshold")
    print("equality assertion passed with final runnable:")
    print(json.dumps({"query_status": full_lcel["query_status"],
                      "match_count": len(full_lcel["matches"])},
                     ensure_ascii=False))

    # --- empty query through the same chain ------------------------------
    try:
        full_chain.invoke("")
    except ValueError as exc:
        print(f"empty query -> ValueError at stage 2 (same as plain): {exc}")
    else:
        raise AssertionError("empty query must fail fast in the chain too")
    return version


if __name__ == "__main__":
    print("=" * 78)
    print("D03-T05 lcel_lab - plain Python FIRST")
    print("=" * 78)

    # Plain chain tests (run before ANY framework import is attempted)
    approval = run_plain_chain("Approval Threshold")
    print("--- plain chain: 'Approval Threshold' ---")
    print(json.dumps(
        {"query_status": approval["query_status"],
         "match_count": len(approval["matches"]),
         "policy_ids": [e["policy_id"] for e in approval["matches"]]},
        ensure_ascii=False, indent=1))
    assert approval["query_status"] == "matches_found"

    # Normalization proof: same result from unnormalized input
    assert (run_plain_chain("  Approval   Threshold  ")
            == run_plain_chain("approval threshold"))
    print("normalization assertion passed: whitespace/case variants "
          "produce identical results")

    # Empty query - behavior defined and tested
    try:
        run_plain_chain("")
    except ValueError as exc:
        print(f"empty query -> defined behavior: ValueError: {exc}")
    else:
        raise AssertionError("empty query must raise ValueError")

    # S03 contract mismatch, plain-Python equivalent: a dict arriving
    # where a string is expected fails AT THE BOUNDARY.
    try:
        normalize_query({"not": "a string"})
    except ValueError as exc:
        print(f"contract mismatch (dict into stage 1) -> ValueError: {exc}")
    else:
        raise AssertionError("type mismatch must fail at the boundary")
    print("(framework equivalent of this mismatch: NOT RUN - see below)")

    print()
    print("=" * 78)
    print("LCEL path (framework import attempted only now)")
    print("=" * 78)
    version = try_lcel()
    print(f"lcel execution status: {'tested, version ' + version if version else 'NOT RUN (framework absent)'}")

    print()
    print("TYPE BOUNDARY: string -> string -> list of evidence "
          "(-> packaged dict at the final stage)")
    print("PIPE MEANING: a | b is function composition - b's result feeds "
          "a; it is NOT a shell pipe and NOT an autonomous agent.")
