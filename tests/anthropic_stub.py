"""A local stand-in for the Anthropic Messages API.

It lets the tests send real HTTP requests through langchain-anthropic and the Anthropic SDK, checks
each request against the documented rules for current Claude models, and returns scripted replies.
"""

import json
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def rule_violations(request: dict) -> list[str]:
    """What the real API would reject on models such as claude-opus-5-6."""
    found = [f"{name} is not accepted" for name in ("temperature", "top_p", "top_k") if name in request]
    if request.get("tool_choice", {}).get("type") in {"any", "tool"}:
        found.append("forced tool use is not accepted")
    if request.get("thinking", {}).get("type") in {"disabled", "enabled"}:
        found.append("thinking must be adaptive")
    if request["messages"][-1]["role"] != "user":
        found.append("assistant prefill is not accepted")
    schema = request.get("output_config", {}).get("format", {}).get("schema")
    if schema:
        found += _schema_violations(schema)
    return found


def _schema_violations(schema: dict) -> list[str]:
    found = []
    if schema.get("type") == "object":
        if schema.get("additionalProperties") is not False:
            found.append("objects need additionalProperties: false")
        if not schema.get("properties"):
            found.append("a dictionary field would come back empty")
    children = [*schema.get("properties", {}).values(), *schema.get("$defs", {}).values()]
    children += [schema["items"]] if isinstance(schema.get("items"), dict) else []
    for child in children:
        found += _schema_violations(child)
    return found


class AnthropicStub:
    """Queue replies with ``reply``; read what was sent from ``requests``."""

    def __init__(self):
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self._replies: deque[dict] = deque()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                stub.requests.append(body)
                stub.headers.append({k.lower(): v for k, v in self.headers.items()})
                if problems := rule_violations(body):
                    message = {
                        "type": "error",
                        "error": {"type": "invalid_request_error", "message": "; ".join(problems)},
                    }
                    self._send(400, message)
                else:
                    self._send(*stub._next(body))

            def _send(self, status: int, payload: dict):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def reply(self, *contents: dict, stop_reason: str = "end_turn", status: int = 200) -> None:
        """Queue one reply per given object. The object becomes the JSON text of the message."""
        for content in contents:
            self._replies.append({"content": content, "stop_reason": stop_reason, "status": status})

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _next(self, request: dict) -> tuple[int, dict]:
        reply = self._replies.popleft()
        if reply["status"] != 200:
            return reply["status"], {
                "type": "error",
                "error": {"type": "api_error", "message": "scripted failure"},
            }
        text = [{"type": "text", "text": json.dumps(reply["content"])}] if reply["content"] else []
        return 200, {
            "id": f"msg_{len(self.requests)}",
            "type": "message",
            "role": "assistant",
            "model": request["model"],
            "content": text,
            "stop_reason": reply["stop_reason"],
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
