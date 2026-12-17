"""Minimal stdio MCP endpoint for a single project and chat session."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.laoyang.tools import Tools, excerpt, redact, specs


def main():
    context = json.loads(Path(sys.argv[1]).read_text())
    tools = Tools(**context)
    for line in sys.stdin:
        message = json.loads(line)
        if "id" not in message:
            continue
        method = message.get("method")
        response = {"jsonrpc": "2.0", "id": message["id"]}
        if method == "initialize":
            result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                      "serverInfo": {"name": "cannibal-train", "version": "1.0"}}
        elif method == "tools/list":
            result = {"tools": specs()}
        elif method == "tools/call":
            params = message["params"]
            try:
                value = tools.call(params["name"], params.get("arguments", {}))
                result = {"content": [{"type": "text", "text": redact(excerpt(value))}]}
            except Exception as exc:
                result = {"isError": True, "content": [{"type": "text", "text": redact(str(exc)[:400])}]}
        elif method == "ping":
            result = {}
        else:
            response["error"] = {"code": -32601, "message": "Method not found"}
        if "error" not in response:
            response["result"] = result
        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
