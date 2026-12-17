"""Make a verified single-file DeepSeek 1214 v3 staging copy readable by v2 Basalt."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

HEADER = struct.Struct("<8sIIQ40s")
ENTRY = struct.Struct("<64sQQ32s16s")
HEADER_BYTES = 64 << 10


def make_compatible(path: Path, expected_sha256: str) -> None:
    with path.open("r+b") as stream:
        header = stream.read(HEADER_BYTES)
        if len(header) != HEADER_BYTES:
            raise ValueError("Incomplete Basalt header")
        magic, version, count, size, reserved = HEADER.unpack_from(header)
        if (magic != b"BASALTMF" or version != 3 or any(reserved)
                or size != os.fstat(stream.fileno()).st_size
                or not 0 < count <= (HEADER_BYTES - HEADER.size) // ENTRY.size):
            raise ValueError("Expected a complete single-file v3 Basalt pack")
        sections = {}
        for entry in range(count):
            raw_name, offset, length, digest, flags = ENTRY.unpack_from(header, HEADER.size + entry * ENTRY.size)
            name = raw_name.rstrip(b"\0").decode()
            if not name or name in sections or any(flags) or not HEADER_BYTES <= offset <= size - length:
                raise ValueError("The pack contains an invalid or multipart section")
            sections[name] = (offset, length, digest)
        if "meta" not in sections:
            raise ValueError("The pack is missing its model metadata")
        offset, length, digest = sections["meta"]
        if not 0 < length <= 32 << 20:
            raise ValueError("Unexpected model metadata size")
        stream.seek(offset)
        raw = stream.read(length)
        if hashlib.sha256(raw).digest() != digest:
            raise ValueError("Model metadata checksum mismatch")
        meta = json.loads(raw)
        if meta.get("arch") != "deepseek41" or "1214" not in meta.get("name", ""):
            raise ValueError("Expected DeepSeek 1214 model metadata")
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256.lower():
            raise ValueError("The staging copy's SHA-256 differs from the published checksum")
        version_bytes = struct.pack("<I", 2)
        stream.seek(8)
        stream.write(version_bytes)
        stream.flush()
        os.fsync(stream.fileno())
        stream.seek(0)
        if stream.read(HEADER_BYTES) != header[:8] + version_bytes + header[12:]:
            raise OSError("The compatibility edit changed other header bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging_copy", type=Path, help="a temporary local copy to update in place")
    parser.add_argument("--sha256", required=True, help="the published SHA-256 before compatibility edits")
    args = parser.parse_args()
    try:
        make_compatible(args.staging_copy, args.sha256)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
