"""Tests for the employee web portal handler and JSON API endpoints."""
from __future__ import annotations

import io
import json
from email.message import Message

from app import HRRequestHandler, build_sections_payload


def _invoke_handler(method: str, path: str, body_obj: dict | None = None) -> tuple[int, dict, bytes]:
    """Invoke HRRequestHandler directly over in-memory streams (no OS sockets required)."""
    raw_req = json.dumps(body_obj).encode("utf-8") if body_obj is not None else b""

    class _MockHandler(HRRequestHandler):
        def __init__(self) -> None:
            self.path = path
            self.command = method
            self.rfile = io.BytesIO(raw_req)
            self.wfile = io.BytesIO()
            self.headers = Message()
            if body_obj is not None:
                self.headers["Content-Type"] = "application/json"
                self.headers["Content-Length"] = str(len(raw_req))
            self._status = 200
            self._resp_headers: dict[str, str] = {}

        def send_response(self, code: int, message: str | None = None) -> None:
            self._status = int(code)

        def send_header(self, keyword: str, value: str) -> None:
            self._resp_headers[keyword.lower()] = value

        def end_headers(self) -> None:
            pass

    handler = _MockHandler()
    if method == "GET":
        handler.do_GET()
    else:
        handler.do_POST()
    return handler._status, handler._resp_headers, handler.wfile.getvalue()


def test_index_and_health():
    status, headers, body = _invoke_handler("GET", "/")
    assert status == 200
    assert "text/html" in headers["content-type"]
    assert "HR Policy Assistant" in body.decode("utf-8")

    h_status, _, h_body = _invoke_handler("GET", "/api/health")
    assert h_status == 200
    assert json.loads(h_body.decode("utf-8")) == {"status": "ok"}


def test_sections_endpoint_excludes_appendix_a():
    status, _, body = _invoke_handler("GET", "/api/sections")
    assert status == 200
    payload = json.loads(body.decode("utf-8"))
    assert payload["count"] == build_sections_payload()["count"]
    assert payload["count"] > 50
    ids = {s["id"] for s in payload["sections"]}
    assert not any(sid.startswith("A.") for sid in ids)
    assert "4.2" in ids


def test_ask_endpoint_covered_uncovered_and_validation():
    status, _, body = _invoke_handler("POST", "/api/ask", {"question": "How many casual leaves do I get in a year?"})
    assert status == 200
    res = json.loads(body.decode("utf-8"))
    assert res["covered"] is True
    assert res["section"].startswith("4.1")

    oos_status, _, oos_body = _invoke_handler("POST", "/api/ask", {"question": "Does the company provide free lunch?"})
    assert oos_status == 200
    oos = json.loads(oos_body.decode("utf-8"))
    assert oos["covered"] is False
    assert oos["section"] is None
    assert "ask hr" in oos["answer"].lower()

    bad_status, _, _ = _invoke_handler("POST", "/api/ask", {"question": "   "})
    assert bad_status == 400
