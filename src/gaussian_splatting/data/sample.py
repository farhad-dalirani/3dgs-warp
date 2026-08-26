from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.data.colmap import ColmapImageRecord


@dataclass(frozen=True)
class DatasetSample:
    """One registered image and its camera, ready for downstream use.

    The COLMAP-specific pose and feature observations remain available through
    ``registered_image`` without leaking those fields into the sample itself.

    Attributes:
        image_id: ID assigned to the registered image by COLMAP. This is not
            necessarily the same as its zero-based index in the dataset.
        pixels: RGB image data with shape ``(height, width, 3)``.
        image_path: Filesystem path from which ``pixels`` was loaded.
        camera: Pinhole camera containing the image's intrinsics and
            world-to-camera pose.
        registered_image: Raw COLMAP image record containing the pose,
            referenced camera ID, filename, and observed feature tracks.
    """

    image_id: int
    pixels: np.ndarray
    image_path: Path
    camera: Camera
    registered_image: ColmapImageRecord
