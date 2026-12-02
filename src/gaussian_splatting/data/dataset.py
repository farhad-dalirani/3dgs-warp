from functools import cache
from pathlib import Path
from typing import Iterator, Literal

import torch

from gaussian_splatting.config.dataset import DatasetConfig, SplitStrategy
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
    cost of decoding the entire dataset at once. The optional per-dataset
    cache retains decoded RGB bytes for views already read.

    Attributes:
        image_paths: Mapping from COLMAP-relative image names to file paths.
        cameras: Camera intrinsics keyed by camera ID.
        images: Registered image poses and observations keyed by image ID.
        points3D: Sparse reconstructed points keyed by 3D point ID.
        image_ids: Sorted tuple mapping positional dataset indices to COLMAP
            image IDs.
        train_image_ids: Ordered COLMAP image IDs assigned to training.
        test_image_ids: Ordered COLMAP image IDs held out for evaluation.
    """

    def __init__(
        self,
        images_dir: str | Path,
        cameras_path: str | Path,
        images_bin_path: str | Path,
        points3D_path: str | Path,
        test_fraction: float = 0.1,
        split_seed: int = 0,
        split_strategy: SplitStrategy = "random",
        *,
        cache_decoded_images: bool = False,
    ) -> None:
        if not 0.0 <= test_fraction < 1.0:
            raise ValueError(
                f"test_fraction must be in [0, 1), received {test_fraction}"
            )

        self.image_paths = read_image_dir(images_dir)
        self._read_image = cache(read_image) if cache_decoded_images else read_image
        self.cameras: dict[int, ColmapCameraRecord] = read_cameras_binary(cameras_path)
        self.images: dict[int, ColmapImageRecord] = read_images_binary(images_bin_path)
        self.points3D: dict[int, ColmapPoint3DRecord] = read_points3D_binary(
            points3D_path
        )
        self.image_ids = tuple(sorted(self.images))
        self.train_image_ids, self.test_image_ids = self._split_image_ids(
            test_fraction=test_fraction,
            split_seed=split_seed,
            split_strategy=split_strategy,
        )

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

    def _split_image_ids(
        self,
        test_fraction: float,
        split_seed: int,
        split_strategy: SplitStrategy = "random",
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Create reproducible train and test partitions of the image IDs."""
        image_count = len(self.image_ids)
        if split_strategy not in ("random", "graphdeco"):
            raise ValueError(f"Unknown split strategy: {split_strategy}")
        if image_count < 2:
            return self.image_ids, ()
        if split_strategy == "graphdeco":
            ordered_ids = sorted(
                self.image_ids, key=lambda image_id: self.images[image_id]["name"]
            )
            train_ids = tuple(
                image_id for index, image_id in enumerate(ordered_ids) if index % 8
            )
            return train_ids, tuple(ordered_ids[::8])

        if test_fraction == 0.0:
            return self.image_ids, ()

        test_count = min(max(round(image_count * test_fraction), 1), image_count - 1)
        generator = torch.Generator().manual_seed(split_seed)
        permutation = torch.randperm(image_count, generator=generator).tolist()
        test_indexes = set(permutation[:test_count])
        train_ids = tuple(
            image_id
            for index, image_id in enumerate(self.image_ids)
            if index not in test_indexes
        )
        test_ids = tuple(
            image_id
            for index, image_id in enumerate(self.image_ids)
            if index in test_indexes
        )
        return train_ids, test_ids

    def get_split_image_ids(
        self,
        split: Literal["train", "test"],
    ) -> tuple[int, ...]:
        """Return the ordered COLMAP image IDs belonging to a split."""
        if split == "train":
            return self.train_image_ids
        if split == "test":
            return self.test_image_ids
        raise ValueError(f"Unknown dataset split: {split}")

    def iter_split(
        self,
        split: Literal["train", "test"],
    ) -> Iterator[DatasetSample]:
        """Lazily load every sample belonging to a train or test split."""
        for image_id in self.get_split_image_ids(split):
            yield self.get_by_image_id(image_id)

    def sample_training_view(
        self,
        generator: torch.Generator | None = None,
    ) -> DatasetSample:
        """Randomly select and load one training view.

        Args:
            generator: Optional PyTorch random generator for reproducible
                sampling. The global CPU generator is used when omitted.

        Returns:
            A randomly selected training sample.

        Raises:
            RuntimeError: If the training split is empty.
        """
        if not self.train_image_ids:
            raise RuntimeError("Cannot sample from an empty training split")
        index = torch.randint(
            len(self.train_image_ids),
            size=(),
            generator=generator,
        ).item()
        return self.get_by_image_id(self.train_image_ids[index])

    def __getitem__(self, index: int) -> DatasetSample:
        """Load a sample by its zero-based dataset index.

        Args:
            index: Position in the sorted sequence of registered image IDs.

        Returns:
            A typed sample containing pixels, a domain camera, and the raw
            registered-image record.

        Raises:
            IndexError: If index is outside the dataset.
        """
        image_id = self.image_ids[index]
        return self.get_by_image_id(image_id)

    def get_by_image_id(self, image_id: int) -> DatasetSample:
        """Load a sample by its COLMAP image ID.

        Args:
            image_id: ID from COLMAP's images.bin.

        Returns:
            The same typed sample as :meth:__getitem__.

        Raises:
            KeyError: If image_id is not registered in the reconstruction.
        """
        image = self.get_registered_image(image_id)
        image_path = self.image_paths[image["name"]]
        pixels = torch.from_numpy(self._read_image(image_path))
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
            camera_id: ID from COLMAP's cameras.bin.

        Returns:
            Camera dictionary containing model, width, height, and
            params.

        Raises:
            KeyError: If camera_id does not exist.
        """
        return self.cameras[camera_id]

    def get_registered_image(self, image_id: int) -> ColmapImageRecord:
        """Get COLMAP pose and observations by registered image ID.

        Args:
            image_id: ID from COLMAP's images.bin.

        Returns:
            Image dictionary containing qvec, tvec, camera_id,
            name, xys, and point3D_ids. Pixel data is not loaded.

        Raises:
            KeyError: If image_id does not exist.
        """
        return self.images[image_id]

    def get_point3D(self, point3D_id: int) -> ColmapPoint3DRecord:
        """Get a sparse COLMAP point by 3D point ID.

        Args:
            point3D_id: ID from COLMAP's points3D.bin.

        Returns:
            Point dictionary containing xyz, rgb, error,
            image_ids, and point2D_idxs.

        Raises:
            KeyError: If point3D_id does not exist.
        """
        return self.points3D[point3D_id]

    def get_point_cloud(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sparse COLMAP point positions and colors in matching order.

        Returns:
            A tuple containing:

            - CPU float32 world-space positions with shape (N, 3).
            - CPU float32 RGB colors with shape (N, 3) and values in
              the range 0--1.

            Both tensors are ordered by ascending COLMAP point ID. An empty
            reconstruction returns two tensors with shape (0, 3).
        """
        if not self.points3D:
            empty = torch.empty((0, 3), dtype=torch.float32)
            return empty, empty.clone()

        point_ids = sorted(self.points3D)
        positions = torch.stack(
            [torch.from_numpy(self.points3D[point_id]["xyz"]) for point_id in point_ids]
        ).to(dtype=torch.float32)
        colors = (
            torch.stack(
                [
                    torch.from_numpy(self.points3D[point_id]["rgb"])
                    for point_id in point_ids
                ]
            )
            .to(dtype=torch.float32)
            .div_(255.0)
        )
        return positions, colors

    def get_camera(self, image_id: int) -> Camera:
        """Get a domain camera for a registered COLMAP image.

        Args:
            image_id: ID from COLMAP's images.bin.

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
        A dataset initialized from the paths resolved by config.
    """
    return ColmapDataset(
        images_dir=config.images_path,
        cameras_path=config.cameras_path,
        images_bin_path=config.images_bin_path,
        points3D_path=config.points3D_path,
        test_fraction=config.test_fraction,
        split_seed=config.split_seed,
        split_strategy=config.split_strategy,
        cache_decoded_images=config.cache_decoded_images,
    )
