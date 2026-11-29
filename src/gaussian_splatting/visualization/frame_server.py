from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Thread
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np

_CANVAS_PAGE = b"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Gaussian splatting render</title>
<style>
    body { margin: 0; overflow: hidden; background: #181818; }
    canvas { display: block; image-rendering: pixelated; }
</style>
<canvas aria-label="Gaussian splatting render"></canvas>
<script>
const canvas = document.querySelector("canvas");
const context = canvas.getContext("2d", {alpha: false});
let image;
let sequence = "";
async function drawFrames() {
    while (true) {
        try {
            const response = await fetch("frame?" + sequence, {cache: "no-store"});
            if (response.status === 404) return;
            if (response.status === 204) continue;
            if (!response.ok) throw new Error("Frame request failed");
            const width = Number(response.headers.get("X-Frame-Width"));
            const height = Number(response.headers.get("X-Frame-Height"));
            const rgb = new Uint8Array(await response.arrayBuffer());
            if (rgb.length !== width * height * 3) throw new Error("Invalid RGB frame");
            if (!image || image.width !== width || image.height !== height) {
                canvas.width = width;
                canvas.height = height;
                image = context.createImageData(width, height);
            }
            const rgba = image.data;
            for (let src = 0, dst = 0; src < rgb.length; src += 3, dst += 4) {
                rgba[dst] = rgb[src];
                rgba[dst + 1] = rgb[src + 1];
                rgba[dst + 2] = rgb[src + 2];
                rgba[dst + 3] = 255;
            }
            context.putImageData(image, 0, 0);
            sequence = response.headers.get("X-Frame-Sequence");
        } catch {
            await new Promise(resolve => setTimeout(resolve, 250));
        }
    }
}
drawFrames();
</script>
</html>
"""


class FrameServer:
    """Serve per-client RGB streams on loopback with one retained frame each."""

    def __init__(self) -> None:
        self._frames: dict[str, tuple[int, np.ndarray] | None] = {}
        self._updated = Condition()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:
                request = urlsplit(self.path)
                _, _, remainder = request.path.partition("/")
                token, _, route = remainder.partition("/")
                if route == "" and self.server_frames.has_stream(token):
                    self.reply(200, _CANVAS_PAGE, "text/html; charset=utf-8")
                    return
                if route == "frame":
                    self.send_frame(token, request.query)
                    return
                self.reply(404)

            def send_frame(self, token: str, previous: str) -> None:
                exists, frame = self.server_frames.wait_for_frame(token, previous)
                if not exists:
                    self.reply(404)
                elif frame is None:
                    self.reply(204)
                else:
                    sequence, pixels = frame
                    height, width = pixels.shape[:2]
                    self.reply(
                        200,
                        memoryview(pixels).cast("B"),
                        "application/octet-stream",
                        {
                            "X-Frame-Width": str(width),
                            "X-Frame-Height": str(height),
                            "X-Frame-Sequence": str(sequence),
                        },
                    )

            def reply(
                self,
                status: int,
                payload: bytes | memoryview = b"",
                content_type: str = "text/plain",
                headers: dict[str, str] | None = None,
            ) -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    for key, value in (headers or {}).items():
                        self.send_header(key, value)
                    self.end_headers()
                    if payload:
                        self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True

            def log_message(self, format: str, *args: object) -> None:
                pass

            server_frames = self

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def connect(self) -> tuple[str, str]:
        """Allocate a stream and return its token and canvas page URL."""
        token = uuid4().hex
        with self._updated:
            self._frames[token] = None
        return token, f"http://127.0.0.1:{self._server.server_port}/{token}/"

    def has_stream(self, token: str) -> bool:
        """Return whether the viewer stream is still connected."""
        with self._updated:
            return token in self._frames

    def publish(self, token: str, pixels: np.ndarray) -> None:
        """Publish an H×W×3 uint8 frame whose pixels will remain immutable."""
        pixels = np.ascontiguousarray(pixels)
        with self._updated:
            if token in self._frames:
                previous = self._frames[token]
                sequence = 1 if previous is None else previous[0] + 1
                self._frames[token] = (sequence, pixels)
                self._updated.notify_all()

    def wait_for_frame(
        self, token: str, previous: str
    ) -> tuple[bool, tuple[int, np.ndarray] | None]:
        """Wait up to five seconds for a newer frame or stream disconnection."""

        def updated() -> bool:
            frame = self._frames.get(token)
            return token not in self._frames or (
                frame is not None and str(frame[0]) != previous
            )

        with self._updated:
            if not self._updated.wait_for(updated, timeout=5):
                return True, None
            return token in self._frames, self._frames.get(token)

    def disconnect(self, token: str) -> None:
        """Release the client's retained frame and wake waiting requests."""
        with self._updated:
            self._frames.pop(token, None)
            self._updated.notify_all()

    def stop(self) -> None:
        """Close all streams and stop listening for HTTP requests."""
        with self._updated:
            self._frames.clear()
            self._updated.notify_all()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
