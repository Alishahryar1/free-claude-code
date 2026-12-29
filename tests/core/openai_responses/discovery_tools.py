"""Client-side tool search definitions shared by translation and transport tests."""

from free_claude_code.core.json_types import JsonObject

SEARCH: JsonObject = {
    "type": "tool_search",
    "execution": "client",
    "description": "Find callable tools.",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
}
AGENTS: JsonObject = {
    "type": "namespace",
    "name": "agents",
    "tools": [
        {
            "type": "function",
            "name": "spawn_agent",
            "defer_loading": True,
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        }
    ],
}
