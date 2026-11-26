"""The worker's health endpoint: `GET /healthz` is 200 while the loop beats and the model is loaded."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 9101
MAX_BEAT_AGE_SECONDS = 60.0


class WorkerHealth:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._beat = time.monotonic()
        self._model_loaded = False

    def beat(self) -> None:
        with self._lock:
            self._beat = time.monotonic()

    def set_model_loaded(self, loaded: bool) -> None:
        with self._lock:
            self._model_loaded = loaded

    def model_loaded(self) -> bool:
        with self._lock:
            return self._model_loaded

    def healthy(self) -> bool:
        with self._lock:
            return self._model_loaded and time.monotonic() - self._beat < MAX_BEAT_AGE_SECONDS


def serve(health: WorkerHealth, host: str = "0.0.0.0", port: int = PORT) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            ok = self.path == "/healthz" and health.healthy()
            status = 200 if ok else (404 if self.path != "/healthz" else 503)
            body = b'{"status":"ok"}' if ok else b'{"status":"unavailable"}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # silence the stdlib access log
            return

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, name="health", daemon=True).start()
    return server
