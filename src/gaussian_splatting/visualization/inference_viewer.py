"""Render novel views in response to a Viser client's camera movements."""

import asyncio
import logging
from math import tan
from threading import Lock

import numpy as np
import torch
import viser

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.inference import render_rgb
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.renderer import Renderer
from gaussian_splatting.utils.geometry import quaternion_to_rotation_matrix
from gaussian_splatting.visualization.frame_png import FramePngEncoder
from gaussian_splatting.visualization.frame_server import FrameServer


def camera_from_view(
    handle: viser.CameraHandle, max_size: int, image_size: tuple[int, int]
) -> Camera:
    """Convert the browser's OpenCV camera pose and vertical FOV for rendering.

    Args:
        handle: Client camera with a camera-to-world orientation and center.
        max_size: Length of the render's longest edge in pixels.
        image_size: Source camera width and height, defining the aspect ratio.

    Returns:
        Pinhole camera with the source camera's aspect ratio.
    """
    width, height = image_size
    scale = max_size / max(width, height)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    focal_length = height / (2.0 * tan(handle.fov / 2.0))
    rotation = quaternion_to_rotation_matrix(
        torch.tensor(handle.wxyz, dtype=torch.float32)
    ).mT.contiguous()
    center = torch.tensor(handle.position, dtype=rotation.dtype)
    return Camera(
        width=width,
        height=height,
        fx=focal_length,
        fy=focal_length,
        cx=width / 2.0,
        cy=height / 2.0,
        rotation=rotation,
        translation=-(rotation @ center),
    )


def _frame_image(url: str, width: int, height: int) -> str:
    """Display a frame at its natural size."""
    return (
        f'<img src="{url}" alt="Gaussian splatting render" '
        f'width="{width}" height="{height}" '
        f'style="grid-area:1/1;width:{width}px;height:{height}px;'
        'max-width:none;max-height:none;image-rendering:pixelated;user-select:none" '
        'decoding="sync" draggable="false">'
    )


def _frame_html(current: str, previous: str) -> str:
    """Keep the cached previous PNG underneath the incoming PNG."""
    return (
        '<div style="position:fixed;inset:0;display:grid;place-items:unsafe center;'
        'overflow:hidden;pointer-events:none;background:#181818">'
        f"{previous}{current}"
        "</div>"
    )


def serve_inference(
    model: GaussianSplattingModel,
    renderer: Renderer,
    initial_camera: Camera,
    port: int,
    max_size: int,
    *,
    world_covariances: torch.Tensor | None = None,
) -> None:
    """Serve an interactive renderer on localhost until interrupted.

    Args:
        model: Trained model on its rendering device.
        renderer: Renderer used to generate RGB frames.
        initial_camera: Pose and vertical FOV of the starting view.
        port: Preferred HTTP port for the local viewer.
        max_size: Length of the render's longest edge in pixels.
        world_covariances: Optional covariance cached for the loaded model.
    """
    position = initial_camera.camera_center.cpu().numpy()
    rotation = initial_camera.rotation.cpu().numpy()
    image_size = (initial_camera.width, initial_camera.height)
    distance = 1.0
    if model.num_gaussians:
        means = model.means_w.detach()[:: max(1, model.num_gaussians // 1024)]
        center = means.median(dim=0).values
        offset = center - initial_camera.camera_center.to(center)
        distance = max(0.01, offset.norm().item())

    server = viser.ViserServer(host="127.0.0.1", port=port, label="Gaussian Splatting")
    frame_server = FrameServer()
    encoder = FramePngEncoder()
    render_lock = Lock()
    workers: dict[int, asyncio.Task[None]] = {}
    logger = logging.getLogger(__name__)

    def render_frame(camera: Camera) -> np.ndarray:
        """Render off the event loop while holding the shared GPU lock."""
        with render_lock:
            return render_rgb(
                model, renderer, camera, world_covariances=world_covariances
            )

    @server.on_client_disconnect
    async def disconnect(client: viser.ClientHandle) -> None:
        worker = workers.pop(client.client_id, None)
        if worker is not None:
            worker.cancel()
        frame_server.disconnect(client.client_id)

    @server.on_client_connect
    async def connect(client: viser.ClientHandle) -> None:
        changed = asyncio.Event()
        frame = client.gui.add_html(_frame_html("", ""))

        @client.camera.on_update
        async def camera_changed(_camera: viser.CameraHandle) -> None:
            changed.set()

        pending: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=1)

        async def render_updates() -> None:
            while True:
                await changed.wait()
                changed.clear()
                try:
                    camera = camera_from_view(client.camera, max_size, image_size)
                    pixels = await asyncio.to_thread(render_frame, camera)
                    # Replace a frame the encoder has yet to start.
                    if pending.full():
                        pending.get_nowait()
                        pending.task_done()
                    pending.put_nowait(pixels)
                except Exception:
                    logger.exception("Could not render client %s", client.client_id)

        async def encode_updates() -> None:
            previous = ""
            while True:
                pixels = await pending.get()
                pending.task_done()
                try:
                    png = await asyncio.to_thread(encoder.encode, pixels)
                    url = frame_server.publish(client.client_id, png)
                    height, width = pixels.shape[:2]
                    current = _frame_image(url, width, height)
                    frame.content = _frame_html(current, previous)
                    previous = current
                except Exception:
                    logger.exception(
                        "Could not encode frame for client %s", client.client_id
                    )

        async def stream_frames() -> None:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(render_updates())
                tasks.create_task(encode_updates())

        workers[client.client_id] = asyncio.create_task(stream_frames())
        changed.set()

    try:
        server.scene.set_up_direction(-rotation[1])
        server.initial_camera.position = position
        server.initial_camera.look_at = position + distance * rotation[2]
        server.initial_camera.fov = float(initial_camera.fov[1])
        print(
            f"Open http://127.0.0.1:{server.get_port()} in your browser. "
            "Press Ctrl+C to stop."
        )
        server.sleep_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        frame_server.stop()
