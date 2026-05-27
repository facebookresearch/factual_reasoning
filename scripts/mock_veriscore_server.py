#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small deterministic VeriScore-compatible server for smoke tests."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class VeriScoreHandler(BaseHTTPRequestHandler):
    n_supported = 3
    n_all_claims = 5

    def do_POST(self) -> None:
        if self.path != "/veriscore":
            self.send_error(404, "expected POST /veriscore")
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(content_length) or b"{}")
            if "question" not in payload or "response" not in payload:
                self.send_error(400, "request must include question and response")
                return
        except json.JSONDecodeError:
            self.send_error(400, "request body must be JSON")
            return

        body = json.dumps(
            {"n_supported": self.n_supported, "n_all_claims": self.n_all_claims}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=42000)
    parser.add_argument("--n-supported", type=int, default=3)
    parser.add_argument("--n-all-claims", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    VeriScoreHandler.n_supported = args.n_supported
    VeriScoreHandler.n_all_claims = args.n_all_claims
    server = ThreadingHTTPServer((args.host, args.port), VeriScoreHandler)
    print(f"Mock VeriScore server listening on http://{args.host}:{args.port}/veriscore")
    server.serve_forever()


if __name__ == "__main__":
    main()
