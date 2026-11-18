import asyncio
import json
import os
import sqlite3

async def run_live():
    # Imports occur only after explicit live opt-in.
    from langchain.agents import create_agent
    from langchain.agents.middleware import (
        ModelCallLimitMiddleware, ToolCallLimitMiddleware,
    )
    from langchain.tools import tool
    from langchain_google_genai import ChatGoogleGenerativeAI

    @tool
    def total_for_currency(currency: str) -> dict:
        """Read the total of fictional receipts in INR or USD. No writes to business data."""
        if currency not in {"INR", "USD"}:
            return {"status": "error", "reason": "currency_not_allowed"}
        # Private in-memory fixture; the model cannot supply SQL or file paths.
        db = sqlite3.connect(":memory:")
        try:
            db.execute("CREATE TABLE receipt(currency TEXT, minor_units INTEGER)")
            db.executemany("INSERT INTO receipt VALUES (?, ?)",
                           [("INR", 11850), ("INR", 5000), ("USD", 500)])
            db.commit()
            db.execute("PRAGMA query_only = ON")
            count, total = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(minor_units), 0) "
                "FROM receipt WHERE currency = ?", (currency,)
            ).fetchone()
            return {"status": "ok", "currency": currency,
                    "minor_units": total, "minor_unit_scale": 2,
                    "record_count": count, "source": "fictional-R13-fixture"}
        finally:
            db.close()

    model = ChatGoogleGenerativeAI(
        model=os.environ["DOCPILOT_GEMINI_MODEL"],
        api_key=os.environ["GEMINI_API_KEY"],
        vertexai=False,
        timeout=20,
        max_retries=0,
        max_tokens=512,
    )
    agent = create_agent(
        model=model, tools=[total_for_currency],
        system_prompt=(
            "Use the approved analytics tool to answer. Preserve currency and units. "
            "If the tool fails, state the failure. Do not invent results or authorize actions."
        ),
        middleware=[
            ModelCallLimitMiddleware(run_limit=3, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=2, exit_behavior="error"),
        ],
    )
    result = await asyncio.wait_for(
        agent.ainvoke({"messages": [{
            "role": "user",
            "content": "What is the total INR amount in the fictional receipts? Use the tool.",
        }]}, config={"recursion_limit": 20}),
        timeout=45,
    )
    successful_results = []
    calls = {}
    for message in result["messages"]:
        requested = getattr(message, "tool_calls", [])
        for call in requested:
            calls[call["id"]] = call["name"]
        print(type(message).__name__,
              "requested_tools=", [call["name"] for call in requested])
        if getattr(message, "type", "") == "tool":
            call_id = getattr(message, "tool_call_id", None)
            try:
                payload = json.loads(message.content)
            except (TypeError, json.JSONDecodeError):
                payload = {}
            if (calls.get(call_id) == "total_for_currency"
                    and payload.get("status") == "ok"):
                successful_results.append(payload)
    print("Verified successful tool results:", successful_results)
    if not successful_results:
        print("NOT PROVEN: no matched successful analytics result.")
    # Text only: do not dump hidden reasoning/signatures or entire SDK objects.
    final = result["messages"][-1]
    if getattr(final, "type", "") == "ai":
        print("Final answer:", getattr(final, "text", "Inspect final visible answer manually."))
    else:
        print("No final assistant answer; treat as incomplete.")

if __name__ == "__main__":
    if os.environ.get("DOCPILOT_ANALYTICS_LIVE") != "1":
        print("NOT RUN: set up the optional SDK/account, then explicitly opt in.")
    else:
        try:
            asyncio.run(run_live())
        except Exception as error:
            print("LIVE RUN FAILED:", type(error).__name__)
            print("Keep a redacted local error record; do not relabel this as success.")
            raise SystemExit(1)