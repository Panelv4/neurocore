import json
import threading
import time
from http.client import HTTPConnection

from nsc.app import NSCHandler, NSCState
from nsc import app as app_module
from http.server import ThreadingHTTPServer


def _request(conn, method, path, body=None):
    headers = {"Content-Type": "application/json"}
    payload = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Length"] = str(len(payload))
    conn.request(method, path, body=payload, headers=headers)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8")
    return resp.status, json.loads(data)


def test_api_basic_lifecycle_simulated_source(tmp_path, monkeypatch):
    # set global state
    state = NSCState(tmp_path / "data")
    app_module.STATE = state
    server = ThreadingHTTPServer(("127.0.0.1", 0), NSCHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.handle_request)  # handle one at a time via loop below
    # easier: serve in background thread
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        status, data = _request(conn, "GET", "/api/health")
        assert status == 200
        assert data["ok"] is True

        status, data = _request(conn, "GET", "/api/status")
        assert status == 200
        assert data["ok"] is True

        status, data = _request(conn, "POST", "/api/acquisition/start", {
            "kind": "synthetic_nsc",
            "config": {"sampling_rate_hz": 100, "n_channels": 4},
            "task_description": "api test",
        })
        assert status == 200
        assert data["ok"] is True

        time.sleep(0.5)
        status, data = _request(conn, "GET", "/api/acquisition/latest?n=50")
        assert status == 200
        assert data["ok"] is True
        assert data["sampling_rate_hz"] == 100
        assert len(data["channels"]) > 0

        status, data = _request(conn, "POST", "/api/recording/save", {"notes": "saved from test"})
        assert status == 200
        assert data["ok"] is True
        exp_id = data["experiment_id"]

        status, data = _request(conn, "POST", "/api/acquisition/stop", {})
        assert status == 200

        status, data = _request(conn, "GET", "/api/experiments")
        assert status == 200
        assert any(e["experiment_id"] == exp_id for e in data["experiments"])

        status, data = _request(conn, "POST", "/api/export/bundle", {"experiment_id": exp_id, "kind": "csv"})
        assert status == 200
        assert data["ok"] is True

        conn.close()
    finally:
        try:
            # stop source if running
            src = state.source
            if src is not None:
                src.stop()
        except Exception:
            pass
        server.shutdown()
        server.server_close()
