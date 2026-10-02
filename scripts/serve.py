#!/usr/bin/env python
"""Serve web/ with correct cache semantics.

`python -m http.server` sends Last-Modified and no Cache-Control. RFC 9111
section 4.2.2 lets a cache assign heuristic freshness in that case, and both
Chromium and WebKit compute it as 10% of the time since Last-Modified
(Firefox uses the lesser of that and one week). The window therefore grows as
a file ages, so a freshly edited stylesheet updates fine for a few minutes and
then silently stops appearing to change.

The fix is to state the policy instead of letting the browser guess:

    Cache-Control: no-cache

This is not "disable caching". The response is still stored; the cache just
has to revalidate with the origin before every reuse, and gets a 304 back if
nothing changed. So a CSS edit is always seen, while the 14 MB runtime and
6.7 MB of weights are fetched once.

`Cache-Control: no-store` would be wrong here. It forbids storage entirely, so
every visit would re-download ~21 MB.

    python scripts/serve.py           # http://localhost:8080
    python scripts/serve.py --port 9000

SimpleHTTPRequestHandler has honoured If-Modified-Since since Python 3.7, so
conditional requests and 304s work without any custom validation logic.
Cloudflare Pages sets its own headers in production, where web/_headers
applies.
"""
import argparse
import functools
import http.server
import os
import socketserver
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")


class RevalidateHandler(http.server.SimpleHTTPRequestHandler):
    """Require revalidation on every reuse, without discarding the stored copy."""

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        sys.stderr.write("%s\n" % (fmt % args))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    if not os.path.isdir(ROOT):
        raise SystemExit(f"no web/ directory at {ROOT}")

    handler = functools.partial(RevalidateHandler, directory=ROOT)
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", args.port), handler) as httpd:
        print(f"serving {ROOT} at http://localhost:{args.port} (revalidates on every load)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")


if __name__ == "__main__":
    main()
