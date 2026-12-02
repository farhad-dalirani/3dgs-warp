from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SplitStrategy = Literal["random", "graphdeco"]


@dataclass(frozen=True)
class DatasetConfig:
    root_dir: str | Path
    images_dir: str | Path = "images"
    colmap_sparse_dir: str | Path = "sparse/0"
    test_fraction: float = 0.1
    split_seed: int = 0
    split_strategy: SplitStrategy = "random"
    cache_decoded_images: bool = False

    def __post_init__(self) -> None:
        if self.split_strategy not in ("random", "graphdeco"):
            raise ValueError(f"Unknown split strategy: {self.split_strategy}")
        if not 0.0 <= self.test_fraction < 1.0:
            raise ValueError(
                f"test_fraction must be in [0, 1), received {self.test_fraction}"
            )

    def _resolve(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else Path(self.root_dir) / path

    @property
    def images_path(self) -> Path:
        return self._resolve(self.images_dir)

    @property
    def colmap_sparse_path(self) -> Path:
        return self._resolve(self.colmap_sparse_dir)

    @property
    def cameras_path(self) -> Path:
        return self.colmap_sparse_path / "cameras.bin"

    @property
    def images_bin_path(self) -> Path:
        return self.colmap_sparse_path / "images.bin"

    @property
    def points3D_path(self) -> Path:
        return self.colmap_sparse_path / "points3D.bin"
