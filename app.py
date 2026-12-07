"""Lightweight web UI server for the Tarangini Softworks HR Policy Assistant.

Run:
    python app.py
Then open http://127.0.0.1:8000 in your browser.
"""
from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from assistant import answer
from assistant.chunker import parse_handbook
from assistant.qa import load_handbook

ROOT = Path(__file__).resolve().parent
INDEX_HTML = ROOT / "web" / "index.html"


def build_sections_payload() -> dict:
    """Return active handbook sections grouped for the UI reference drawer."""
    parsed = parse_handbook(load_handbook())
    sections = [
        {
            "id": sec.section_id,
            "title": sec.title,
            "label": sec.label,
            "chapter": f"{sec.chapter_num}. {sec.chapter_title}",
            "body": sec.body,
        }
        for sec in parsed.active_sections
    ]
    return {"count": len(sections), "sections": sections}


class HRRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the HR assistant UI and JSON API."""

    def log_message(self, format: str, *args) -> None:
        # Keep console output clean; override default stderr logging.
        return

    def _send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html_bytes: bytes) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            if not INDEX_HTML.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "web/index.html not found"})
                return
            self._send_html(INDEX_HTML.read_bytes())
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        if path == "/api/sections":
            try:
                self._send_json(HTTPStatus.OK, build_sections_payload())
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/api/ask":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return

        if length <= 0 or length > 16384:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body must be 1..16384 bytes"})
            return

        raw_body = self.rfile.read(length)
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        question = data.get("question") if isinstance(data, dict) else None
        if not isinstance(question, str) or not question.strip():
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'question' must be a non-empty string"})
            return

        result = answer(question.strip())
        self._send_json(
            HTTPStatus.OK,
            {
                "question": question.strip(),
                "answer": result["answer"],
                "section": result["section"],
                "covered": result["section"] is not None,
            },
        )


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    return ThreadingHTTPServer((host, port), HRRequestHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HR Policy Assistant web portal.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    server = create_server(args.host, args.port)
    print(f"HR Policy Assistant running at http://{args.host}:{args.port}  (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
