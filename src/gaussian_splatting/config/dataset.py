from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetConfig:
    root_dir: str | Path
    images_dir: str | Path = "images"
    colmap_sparse_dir: str | Path = "sparse/0"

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
