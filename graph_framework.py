"""D04-T04 - the SAME workflow expressed with LangGraph StateGraph.

WORKBOOK RULES HONORED HERE
  * Business logic is NOT duplicated: every node is the exact function
    from graph.py (load_node, validate_node, decide_node, finish_node,
    request_info_node, proposal_node) - this file only wires them into a
    framework graph.
  * DocState is reused as the schema; there is no second state type.
  * Edges: START -> load -> load validate -> decide, then ONE explicit
    conditional edge (route_after_decide with the ROUTES label map), then
    each terminal node -> END. ACYCLIC - no loops are added here; the
    step budget lives inside the nodes/runner, not in graph topology.
  * "proposed" routes to proposal_node, never to an approval: the
    framework adds no authority - only topology.

Framework status: recorded at the top of evidence/day04/04-langgraph.txt
(langgraph version is printed by this module when run).
"""
from __future__ import annotations

import json
import sys

from langgraph.graph import END, START, StateGraph

from graph import (  # noqa: E402  (student plain-Python implementation)
    ROUTES, DocState, decide_node, finish_node, initial_state, load_node,
    proposal_node, request_info_node, run_plain, validate_node,
)


def framework_route(update: dict) -> str:
    """Conditional path function for LangGraph.

    LangGraph hands the decide node's OUTPUT (a dict) to the path
    function - not a bare status string. This wrapper only adapts the
    calling convention: it returns the BUSINESS STATUS as the route
    LABEL, and the endpoints map ROUTES (status label -> node name)
    performs the translation - the same map the plain runner uses, so
    both runners share one routing truth. No routing rules live here.
    """
    return update["status"]


def build_graph(checkpointer=None):
    """Build the acyclic StateGraph and compile it.

    Node functions are imported from graph.py unchanged - the framework
    only decides WHO RUNS WHEN (topology), not WHAT RUNS (business).

    `checkpointer` is optional (None = no persistence, the default): the
    T06 thread-isolation test compiles the SAME topology with an
    InMemorySaver without duplicating a single wiring line.
    """
    builder = StateGraph(DocState)

    # 1. named nodes (the same functions plain run_plain executes)
    builder.add_node("load", load_node)
    builder.add_node("validate", validate_node)
    builder.add_node("decide", decide_node)
    builder.add_node("finish", finish_node)
    builder.add_node("request_info", request_info_node)
    builder.add_node("proposal", proposal_node)

    # 2. the linear prefix, exactly as specified: START -> load -> validate
    builder.add_edge(START, "load")
    builder.add_edge("load", "validate")
    builder.add_edge("validate", "decide")

    # 3. conditional routing AFTER decide with EXPLICIT route labels:
    #    framework_route returns the business status as the LABEL
    #    ("blocked" | "needs_info" | "proposed" | "needs_review") and
    #    ROUTES maps each label to its node name - the same map the plain
    #    runner uses, so one routing truth serves both implementations
    #    (needs_review -> finish since D09-T05; the packet keeps the
    #    business_status, the node just builds it).
    builder.add_conditional_edges(
        "decide",
        framework_route,
        ROUTES,          # explicit label -> node-name map (visible diagram)
    )

    # 4. terminal nodes -> END (acyclic; no loop exists in this version)
    builder.add_edge("finish", END)
    builder.add_edge("request_info", END)
    builder.add_edge("proposal", END)

    return builder.compile(checkpointer=checkpointer)


# Compiled once at import; reused by every run below.
GRAPH = build_graph()


def run_framework(document_id: str, request_id: str) -> dict:
    """Invoke the compiled graph with a FRESH initial state."""
    return GRAPH.invoke(initial_state(document_id, request_id))


def _compare(document_id: str) -> dict:
    """Run BOTH runners on the same fresh input and compare correctness.

    Timing is deliberately ignored (workbook: correctness comparison
    only). Compared keys: status, missing, issues, step_count.
    """
    plain = run_plain(initial_state(document_id, "req-cmp-plain"))
    framework = run_framework(document_id, "req-cmp-framework")
    keys = ("status", "missing", "issues", "step_count")
    plain_view = {k: plain[k] for k in keys}
    fw_view = {k: framework.get(k) for k in keys}
    return {
        "document_id": document_id,
        "plain": plain_view,
        "framework": fw_view,
        "match": plain_view == fw_view,
        # extra visibility: which terminal node the framework executed
        "framework_last_event": framework["observations"][-1],
    }


def main() -> int:
    import importlib.metadata as md

    print("=" * 96)
    print("D04-T04 - LangGraph StateGraph vs run_plain (correctness only)")
    print("=" * 96)
    for pkg in ("langgraph", "langgraph-checkpoint", "langgraph-prebuilt",
                "langgraph-sdk", "langchain-core", "langchain-protocol"):
        try:
            print(f"  {pkg}: {md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"  {pkg}: NOT INSTALLED")

    print("\nGraph topology (compiled, acyclic):")
    print("  START -> load -> validate -> decide "
          "--[conditional: blocked|needs_info|proposed|needs_review]--> "
          "finish | request_info | proposal -> END")

    all_match = True
    for doc in ("dev-clean-001", "dev-missing-currency-003"):
        result = _compare(doc)
        all_match = all_match and result["match"]
        print(f"\n--- {doc} ---")
        print("  plain     :", json.dumps(result["plain"], ensure_ascii=False))
        print("  framework :", json.dumps(result["framework"], ensure_ascii=False))
        print("  match:", result["match"])
        print("  framework last event:",
              json.dumps(result["framework_last_event"], ensure_ascii=False))

    print("\nOBSERVATIONS:")
    print("  - both runners produce identical status/missing/issues/step_count")
    print("    on both fixtures" if all_match else "  - MISMATCH FOUND (see above)")
    print("  - no approval anywhere: proposal/review packets keep approved=False")
    print("  - acyclic graph, no recursion, default recursion_limit never hit")
    print(f"\nRESULT: {'ALL MATCH' if all_match else 'MISMATCH'}")
    return 0 if all_match else 1


if __name__ == "__main__":
    sys.exit(main())
