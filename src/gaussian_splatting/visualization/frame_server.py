from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread
from uuid import uuid4


class FrameServer:
    def __init__(self) -> None:
        self._frames: dict[int, deque[tuple[str, bytes]]] = {}
        self._lock = Lock()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                frame = self.server_frames.get_frame(self.path)
                if frame is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(frame)))
                # Frame URLs are immutable and can be reused by the HTML overlay.
                self.send_header("Cache-Control", "private, max-age=3600, immutable")
                self.end_headers()
                self.wfile.write(frame)

            def log_message(self, format: str, *args: object) -> None:
                pass

            server_frames = self

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def publish(self, client_id: int, frame: bytes) -> str:
        path = f"/{client_id}/{uuid4().hex}.png"
        with self._lock:
            frames = self._frames.setdefault(client_id, deque(maxlen=4))
            frames.append((path, frame))
        return f"http://127.0.0.1:{self._server.server_port}{path}"

    def get_frame(self, path: str) -> bytes | None:
        _, _, remainder = path.partition("/")
        client, _, _ = remainder.partition("/")
        if not client.isascii() or not client.isdecimal() or len(client) > 20:
            return None
        with self._lock:
            return next(
                (
                    frame
                    for key, frame in self._frames.get(int(client), ())
                    if key == path
                ),
                None,
            )

    def disconnect(self, client_id: int) -> None:
        with self._lock:
            self._frames.pop(client_id, None)

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
