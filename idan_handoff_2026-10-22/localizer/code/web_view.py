#!/usr/bin/env python3
"""
web_view.py - see what the Pi sees, in the PC's browser (the Pi has no screen).

    yolo_mission.py ... --web 8080      then on the PC:  http://<pi-address>:8080

One small picture a second (the camera picture with what was found, the
position and the state), so it costs the Pi almost nothing.
"""
from __future__ import annotations
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>drone</title>
<style>body{background:#111;color:#ddd;font:15px sans-serif;margin:12px}img{max-width:100%;border:1px solid #444}</style>
</head><body><div>live from the Pi - refreshes every second</div><img id="v" src="/frame.jpg">
<script>setInterval(()=>{document.getElementById('v').src='/frame.jpg?'+Date.now()},1000)</script>
</body></html>"""


class WebView:
    def __init__(self, port=8080):
        self.jpg = b""
        self.lock = threading.Lock()
        view = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/frame.jpg"):
                    with view.lock:
                        body, ctype = view.jpg, "image/jpeg"
                else:
                    body, ctype = PAGE, "text/html; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("0.0.0.0", port), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        print(f"  live view: open http://<this Pi's address>:{port} on the PC")

    def update(self, jpg_bytes):
        with self.lock:
            self.jpg = jpg_bytes
