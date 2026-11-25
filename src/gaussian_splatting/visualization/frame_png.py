import ctypes
import struct
import zlib
from ctypes.util import find_library
from io import BytesIO

import numpy as np
from PIL import Image


def _chunk(kind: bytes, data: bytes) -> bytes:
    payload = kind + data
    return (
        struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload))
    )


class FramePngEncoder:
    def __init__(self) -> None:
        self._library = None
        try:
            library = ctypes.CDLL(find_library("deflate") or "libdeflate.so.0")
            library.libdeflate_alloc_compressor.argtypes = [ctypes.c_int]
            library.libdeflate_alloc_compressor.restype = ctypes.c_void_p
            library.libdeflate_free_compressor.argtypes = [ctypes.c_void_p]
            library.libdeflate_free_compressor.restype = None
            library.libdeflate_zlib_compress.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            library.libdeflate_zlib_compress.restype = ctypes.c_size_t
            library.libdeflate_zlib_compress_bound.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            library.libdeflate_zlib_compress_bound.restype = ctypes.c_size_t
        except (OSError, AttributeError):
            return
        self._library = library

    def encode(self, pixels: np.ndarray) -> bytes:
        library = self._library
        if library is not None:
            compressor = library.libdeflate_alloc_compressor(1)
            if compressor:
                try:
                    return self._encode_fast(pixels, library, compressor)
                finally:
                    library.libdeflate_free_compressor(compressor)

        with BytesIO() as buffer:
            Image.fromarray(pixels).save(buffer, format="PNG", compress_level=1)
            return buffer.getvalue()

    @staticmethod
    def _encode_fast(
        pixels: np.ndarray, library: ctypes.CDLL, compressor: int
    ) -> bytes:
        height, width = pixels.shape[:2]
        rows = pixels.reshape(height, 3 * width)
        filtered = np.empty((height, 3 * width + 1), dtype=np.uint8)
        filtered[:, 0] = 1  # PNG Sub filter.
        filtered[:, 1:4] = rows[:, :3]
        np.subtract(rows[:, 3:], rows[:, :-3], out=filtered[:, 4:])

        bound = library.libdeflate_zlib_compress_bound(compressor, filtered.nbytes)
        output = ctypes.create_string_buffer(bound)
        size = library.libdeflate_zlib_compress(
            compressor, filtered.ctypes.data, filtered.nbytes, output, bound
        )
        if not size:
            raise RuntimeError("Could not compress PNG frame")
        header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", output[:size])
            + _chunk(b"IEND", b"")
        )
