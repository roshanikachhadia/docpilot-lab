import os

def summarize(messages: list[dict[str, str]]) -> dict:
    if os.environ.get("DOCPILOT_AISUITE_LIVE") != "1":
        return {"mode": "mock", "text": "Receipt needs review.", "usage": None}
    import aisuite as ai  # type: ignore
    client = ai.Client()
    response = client.chat.completions.create(
        model=os.environ["DOCPILOT_AISUITE_MODEL"],
        messages=messages,
    )
    return {
        "mode": "live",
        "text": response.choices[0].message.content,
        "usage": str(getattr(response, "usage", None)),
    }

messages = [
    {"role": "system", "content": "Summarize evidence; never authorize actions."},
    {"role": "user", "content": "Fictional receipt: TOTAL 118.50 INR."},
]
print(summarize(messages))
