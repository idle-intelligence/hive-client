#!/usr/bin/env python3
"""Serve web/ for local work, with the headers the page needs. Python standard library only.

The page needs cross-origin isolation (Cross-Origin-Opener-Policy and
Cross-Origin-Embedder-Policy) so the lean engine can run on CPU threads when
there is no WebGPU. Cloudflare Pages sets the same headers from web/_headers.

This server does not proxy /ws. Point the page at a hub with
?hub=ws://localhost:8080/ws, or serve it from the hub's own host.

Usage: scripts/serve.py [--port 5173] [--bind 127.0.0.1]
"""
import argparse
import functools
import http.server
import pathlib


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5173)
    ap.add_argument("--bind", default="127.0.0.1")
    args = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parent.parent / "web"
    handler = functools.partial(Handler, directory=str(root))
    with http.server.ThreadingHTTPServer((args.bind, args.port), handler) as httpd:
        print(f"serving {root} on http://{args.bind}:{args.port}")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
