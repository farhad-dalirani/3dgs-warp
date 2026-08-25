import struct
from typing import BinaryIO


def read_next_bytes(
    file: BinaryIO,
    num_bytes: int,
    format_char_sequence: str,
    endian_character: str = "<",
) -> tuple:
    """Read and unpack one little-endian value sequence from a binary file.

    Args:
        file: Open binary file positioned at the sequence to read.
        num_bytes: Exact number of bytes to consume.
        format_char_sequence: ``struct`` format characters without endianness.
        endian_character: Byte-order prefix; COLMAP binary files use ``"<"``.

    Returns:
        Tuple containing the unpacked values in format-string order.

    Raises:
        struct.error: If the requested bytes cannot be unpacked with the given
            format.
    """
    data = file.read(num_bytes)
    return struct.unpack(endian_character + format_char_sequence, data)
