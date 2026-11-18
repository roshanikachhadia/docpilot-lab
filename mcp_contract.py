import json

TOOL = {
    "name": "get_receipt",
    "description": "Read one approved fictional receipt by ID; no writes.",
    "inputSchema": {
        "type": "object",
        "properties": {"doc_id": {"type": "string"}},
        "required": ["doc_id"],
        "additionalProperties": False,
    },
}
APPROVED = {"R1": "TOTAL: 118.50 INR"}

def call_tool(name, arguments):
    if name != TOOL["name"]:
        raise ValueError("unknown tool")
    if not isinstance(arguments, dict) or set(arguments) != {"doc_id"}:
        raise ValueError("invalid argument keys")
    doc_id = arguments["doc_id"]
    if not isinstance(doc_id, str) or doc_id not in APPROVED:
        raise ValueError("document not allowlisted")
    return {"content": [{"type": "text", "text": APPROVED[doc_id]}],
            "isError": False}

print(json.dumps({"tools": [TOOL]}, indent=2))
print(json.dumps(call_tool("get_receipt", {"doc_id": "R1"})))
for bad in [{"doc_id": "../private"}, {"doc_id": "R1", "execute": True}]:
    try:
        call_tool("get_receipt", bad)
    except ValueError as error:
        print("DENIED:", str(error))
