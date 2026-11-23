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


def camera_from_view(handle: viser.CameraHandle, max_size: int) -> Camera:
    """Convert the browser's OpenCV camera pose and vertical FOV for rendering.

    Args:
        handle: Client camera with a camera-to-world orientation and center.
        max_size: Maximum width or height of the render in pixels.

    Returns:
        Pinhole camera in the browser viewport's aspect ratio.
    """
    width, height = max(1, handle.image_width), max(1, handle.image_height)
    scale = min(1.0, max_size / max(width, height))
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


def serve_inference(
    model: GaussianSplattingModel,
    renderer: Renderer,
    initial_camera: Camera,
    port: int,
    max_size: int,
) -> None:
    """Serve an interactive renderer on localhost until interrupted.

    Args:
        model: Trained model on its rendering device.
        renderer: Renderer used to generate RGB frames.
        initial_camera: Pose and vertical FOV of the starting view.
        port: Preferred HTTP port for the local viewer.
        max_size: Maximum image dimension of a settled frame.
    """
    position = initial_camera.camera_center.cpu().numpy()
    rotation = initial_camera.rotation.cpu().numpy()
    distance = 1.0
    if model.num_gaussians:
        means = model.means_w.detach()[:: max(1, model.num_gaussians // 1024)]
        center = means.median(dim=0).values
        offset = center - initial_camera.camera_center.to(center)
        distance = max(0.01, offset.norm().item())

    server = viser.ViserServer(host="127.0.0.1", port=port, label="Gaussian Splatting")
    render_lock = Lock()
    workers: dict[int, asyncio.Task[None]] = {}
    logger = logging.getLogger(__name__)

    def render_frame(camera: Camera) -> np.ndarray:
        """Render an RGB byte image while holding the shared renderer lock."""
        with render_lock:
            return render_rgb(model, renderer, camera)

    @server.on_client_disconnect
    async def disconnect(client: viser.ClientHandle) -> None:
        worker = workers.pop(client.client_id, None)
        if worker is not None:
            worker.cancel()

    @server.on_client_connect
    async def connect(client: viser.ClientHandle) -> None:
        changed = asyncio.Event()

        @client.camera.on_update
        async def camera_changed(_camera: viser.CameraHandle) -> None:
            changed.set()

        async def send_frame(size: int) -> None:
            camera = camera_from_view(client.camera, size)
            pixels = await asyncio.to_thread(render_frame, camera)
            client.scene.set_background_image(pixels, format="jpeg")

        async def render_updates() -> None:
            while True:
                await changed.wait()
                changed.clear()
                try:
                    await send_frame(max(1, max_size // 2))
                    try:
                        await asyncio.wait_for(changed.wait(), timeout=0.2)
                    except asyncio.TimeoutError:
                        await send_frame(max_size)
                except Exception:
                    logger.exception("Could not render client %s", client.client_id)

        workers[client.client_id] = asyncio.create_task(render_updates())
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
