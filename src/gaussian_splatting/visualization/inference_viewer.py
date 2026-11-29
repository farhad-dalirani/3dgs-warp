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
    width, height = _view_size(image_size, max_size)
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


def _view_size(image_size: tuple[int, int], max_size: int) -> tuple[int, int]:
    """Scale the source aspect ratio to the requested longest edge."""
    width, height = image_size
    scale = max_size / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _frame_html(url: str, width: int, height: int) -> str:
    """Center a native-size canvas overlay without capturing camera controls."""
    return (
        '<div style="position:fixed;inset:0;display:grid;place-items:unsafe center;'
        'overflow:hidden;pointer-events:none;background:#181818">'
        f'<iframe src="{url}" title="Gaussian splatting render" tabindex="-1" '
        f'width="{width}" height="{height}" style="border:0"></iframe>'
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
    render_lock = Lock()
    workers: dict[int, tuple[asyncio.Task[None], str]] = {}
    logger = logging.getLogger(__name__)

    def render_frame(camera: Camera) -> np.ndarray:
        """Render off the event loop while holding the shared GPU lock."""
        with render_lock:
            return render_rgb(
                model, renderer, camera, world_covariances=world_covariances
            )

    @server.on_client_disconnect
    async def disconnect(client: viser.ClientHandle) -> None:
        stream = workers.pop(client.client_id, None)
        if stream is not None:
            worker, token = stream
            worker.cancel()
            frame_server.disconnect(token)

    @server.on_client_connect
    async def connect(client: viser.ClientHandle) -> None:
        changed = asyncio.Event()
        token, url = frame_server.connect()
        client.gui.add_html(_frame_html(url, *_view_size(image_size, max_size)))

        @client.camera.on_update
        async def camera_changed(_camera: viser.CameraHandle) -> None:
            changed.set()

        async def render_updates() -> None:
            while True:
                await changed.wait()
                changed.clear()
                try:
                    camera = camera_from_view(client.camera, max_size, image_size)
                    pixels = await asyncio.to_thread(render_frame, camera)
                    frame_server.publish(token, pixels)
                except Exception:
                    logger.exception("Could not render client %s", client.client_id)

        workers[client.client_id] = (asyncio.create_task(render_updates()), token)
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
