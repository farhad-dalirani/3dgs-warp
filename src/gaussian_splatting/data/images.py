from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_IMAGE_EXTENSIONS = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)


def downscaled_image_size(width: int, height: int, downscale: int) -> tuple[int, int]:
    """Return rounded (width, height) for a positive downscale factor."""
    return max(1, round(width / downscale)), max(1, round(height / downscale))


def read_image(path: str | Path) -> np.ndarray:
    """Read an image file as an RGB NumPy array.

    Args:
        path: Path to an image file.

    Returns:
        A uint8 array of shape (height, width, 3) in RGB channel order.
        Pixel values are in the range 0--255. Grayscale, palette, and RGBA
        images are converted to RGB; alpha channels are discarded.

    Raises:
        OSError: If the file cannot be opened or decoded as an image.
    """
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def read_image_dir(
    path: str | Path,
    recursive: bool = True,
    extensions: set[str] | frozenset[str] = DEFAULT_IMAGE_EXTENSIONS,
) -> dict[str, Path]:
    """Find image files in a directory without loading their pixel data.

    Args:
        path: Root image directory, such as a COLMAP dataset's images
            directory.
        recursive: Whether to include images in nested directories.
        extensions: Accepted filename extensions. Matching is case-insensitive.

    Returns:
        A dict[str, Path] in which:

        - Each key is the image's POSIX-style path relative to path. These
          keys match the names stored in COLMAP's images.bin, including
          nested paths such as "sequence/frame_001.jpg".
        - Each value is the corresponding resolved absolute Path on disk.

        For example, reading /dataset/images could return::

            {
                "frame_001.jpg": Path("/dataset/images/frame_001.jpg"),
                "sequence/frame_002.png": Path(
                    "/dataset/images/sequence/frame_002.png"
                ),
            }

        The dictionary is ordered alphabetically by relative filename. Image
        pixels are not loaded, so callers can open only the files they need.

    Raises:
        NotADirectoryError: If path is not an existing directory.
    """
    root = Path(path).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"Image directory does not exist: {root}")

    normalized_extensions = {extension.lower() for extension in extensions}
    candidates = root.rglob("*") if recursive else root.glob("*")
    image_paths = sorted(
        candidate
        for candidate in candidates
        if candidate.is_file() and candidate.suffix.lower() in normalized_extensions
    )

    return {
        image_path.relative_to(root).as_posix(): image_path.resolve()
        for image_path in image_paths
    }
