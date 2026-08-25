import struct
from typing import BinaryIO


def read_next_bytes(
    file: BinaryIO,
    num_bytes: int,
    format_char_sequence: str,
    endian_character: str = "<",
) -> tuple:
    data = file.read(num_bytes)
    return struct.unpack(endian_character + format_char_sequence, data)
