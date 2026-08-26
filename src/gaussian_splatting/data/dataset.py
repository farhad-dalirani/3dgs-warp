from pathlib import Path

import torch

from gaussian_splatting.config import DatasetConfig
from gaussian_splatting.data.camera import Camera
from gaussian_splatting.data.colmap import (
    ColmapCameraRecord,
    ColmapImageRecord,
    ColmapPoint3DRecord,
    read_cameras_binary,
    read_images_binary,
    read_points3D_binary,
)
from gaussian_splatting.data.images import read_image, read_image_dir
from gaussian_splatting.data.sample import DatasetSample


class ColmapDataset:
    """Dataset combining source images with a COLMAP sparse reconstruction.

    The COLMAP metadata and image paths are read during construction. Image
    pixels are loaded lazily when a sample is requested, avoiding the memory
    cost of decoding the entire dataset at once.

    Attributes:
        image_paths: Mapping from COLMAP-relative image names to file paths.
        cameras: Camera intrinsics keyed by camera ID.
        images: Registered image poses and observations keyed by image ID.
        points3D: Sparse reconstructed points keyed by 3D point ID.
        image_ids: Sorted tuple mapping positional dataset indices to COLMAP
            image IDs.
    """

    def __init__(
        self,
        images_dir: str | Path,
        cameras_path: str | Path,
        images_bin_path: str | Path,
        points3D_path: str | Path,
    ) -> None:
        self.image_paths = read_image_dir(images_dir)
        self.cameras: dict[int, ColmapCameraRecord] = read_cameras_binary(cameras_path)
        self.images: dict[int, ColmapImageRecord] = read_images_binary(images_bin_path)
        self.points3D: dict[int, ColmapPoint3DRecord] = read_points3D_binary(
            points3D_path
        )
        self.image_ids = tuple(sorted(self.images))

        missing_images = sorted(
            image["name"]
            for image in self.images.values()
            if image["name"] not in self.image_paths
        )
        if missing_images:
            preview = ", ".join(missing_images[:3])
            remainder = len(missing_images) - 3
            if remainder > 0:
                preview += f", and {remainder} more"
            raise FileNotFoundError(
                f"{len(missing_images)} registered COLMAP images are missing: {preview}"
            )

    def __len__(self) -> int:
        """Return the number of registered COLMAP images."""
        return len(self.image_ids)

    def __getitem__(self, index: int) -> DatasetSample:
        """Load a sample by its zero-based dataset index.

        Args:
            index: Position in the sorted sequence of registered image IDs.

        Returns:
            A typed sample containing pixels, a domain camera, and the raw
            registered-image record.

        Raises:
            IndexError: If ``index`` is outside the dataset.
        """
        image_id = self.image_ids[index]
        return self.get_by_image_id(image_id)

    def get_by_image_id(self, image_id: int) -> DatasetSample:
        """Load a sample by its COLMAP image ID.

        Args:
            image_id: ID from COLMAP's ``images.bin``.

        Returns:
            The same typed sample as :meth:`__getitem__`.

        Raises:
            KeyError: If ``image_id`` is not registered in the reconstruction.
        """
        image = self.get_registered_image(image_id)
        image_path = self.image_paths[image["name"]]
        pixels = torch.from_numpy(read_image(image_path))
        pixels = (
            pixels.permute(2, 0, 1).contiguous().to(dtype=torch.float32).div_(255.0)
        )
        return DatasetSample(
            image_id=image_id,
            pixels=pixels,
            image_path=image_path,
            camera=self.get_camera(image_id),
            colmap_image=image,
        )

    def get_camera_record(self, camera_id: int) -> ColmapCameraRecord:
        """Get raw COLMAP camera intrinsics by camera ID.

        Args:
            camera_id: ID from COLMAP's ``cameras.bin``.

        Returns:
            Camera dictionary containing ``model``, ``width``, ``height``, and
            ``params``.

        Raises:
            KeyError: If ``camera_id`` does not exist.
        """
        return self.cameras[camera_id]

    def get_registered_image(self, image_id: int) -> ColmapImageRecord:
        """Get COLMAP pose and observations by registered image ID.

        Args:
            image_id: ID from COLMAP's ``images.bin``.

        Returns:
            Image dictionary containing ``qvec``, ``tvec``, ``camera_id``,
            ``name``, ``xys``, and ``point3D_ids``. Pixel data is not loaded.

        Raises:
            KeyError: If ``image_id`` does not exist.
        """
        return self.images[image_id]

    def get_point3D(self, point3D_id: int) -> ColmapPoint3DRecord:
        """Get a sparse COLMAP point by 3D point ID.

        Args:
            point3D_id: ID from COLMAP's ``points3D.bin``.

        Returns:
            Point dictionary containing ``xyz``, ``rgb``, ``error``,
            ``image_ids``, and ``point2D_idxs``.

        Raises:
            KeyError: If ``point3D_id`` does not exist.
        """
        return self.points3D[point3D_id]

    def get_camera(self, image_id: int) -> Camera:
        """Get a domain camera for a registered COLMAP image.

        Args:
            image_id: ID from COLMAP's ``images.bin``.

        Returns:
            Camera containing the image's intrinsics and world-to-camera pose.

        Raises:
            KeyError: If the image or its referenced camera does not exist.
        """
        image = self.get_registered_image(image_id)
        camera = self.get_camera_record(image["camera_id"])
        return Camera.from_colmap(camera, image)


def create_colmap_dataset(config: DatasetConfig) -> ColmapDataset:
    """Create a COLMAP dataset from a dataset configuration.

    Args:
        config: Dataset directory and COLMAP path configuration.

    Returns:
        A dataset initialized from the paths resolved by ``config``.
    """
    return ColmapDataset(
        images_dir=config.images_path,
        cameras_path=config.cameras_path,
        images_bin_path=config.images_bin_path,
        points3D_path=config.points3D_path,
    )
