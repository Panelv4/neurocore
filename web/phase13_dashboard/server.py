#!/usr/bin/env python3
import json, os, sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
STATUS = Path(os.environ.get('PHASE13_STATUS', ROOT.parents[1] / 'artifacts' / 'phase13_live' / 'status.json'))

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def log_message(self, fmt, *args):
        sys.stdout.write(fmt % args + "\n")
        sys.stdout.flush()

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/status.json':
            try:
                data = STATUS.read_bytes() if STATUS.exists() else b'{"status":"waiting","log":["status.json not created yet"],"matrix":[],"progress":{"percent":0,"completed_steps":0,"total_steps":0}}'
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as e:
                msg = json.dumps({'status':'error','error':str(e)}).encode()
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
            return
        return super().do_GET()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', '8765'))
    server = ThreadingHTTPServer(('0.0.0.0', port), Handler)
    print(f'Serving Phase 13 dashboard on http://0.0.0.0:{port}', flush=True)
    print(f'Status file: {STATUS}', flush=True)
    server.serve_forever()
