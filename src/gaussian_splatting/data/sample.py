from dataclasses import dataclass
from pathlib import Path

import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.data.colmap import ColmapImageRecord


@dataclass(frozen=True)
class DatasetSample:
    """One registered image and its camera, ready for downstream use.

    The COLMAP-specific pose and feature observations remain available through
    ``colmap_image`` without leaking those fields into the sample itself.

    Attributes:
        image_id: ID assigned to the registered image by COLMAP. This is not
            necessarily the same as its zero-based index in the dataset.
        pixels: CPU ``float32`` RGB tensor with shape ``(3, height, width)``
            and values in the range 0--1.
        image_path: Filesystem path from which ``pixels`` was loaded.
        camera: Pinhole camera containing the image's intrinsics and
            world-to-camera pose.
        colmap_image: Raw COLMAP image record containing the pose,
            referenced camera ID, filename, and observed feature tracks.
    """

    image_id: int
    pixels: torch.Tensor
    image_path: Path
    camera: Camera
    colmap_image: ColmapImageRecord

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
    ) -> "DatasetSample":
        """Return a sample whose training tensors use a device or dtype."""
        return DatasetSample(
            image_id=self.image_id,
            pixels=self.pixels.to(
                device=device,
                dtype=dtype,
                non_blocking=non_blocking,
            ),
            image_path=self.image_path,
            camera=self.camera.to(device=device, dtype=dtype),
            colmap_image=self.colmap_image,
        )
