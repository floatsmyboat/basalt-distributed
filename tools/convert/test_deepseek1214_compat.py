"""Validate the exact header edit on a miniature single-file DeepSeek pack."""

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from deepseek1214_compat import ENTRY, HEADER, HEADER_BYTES, make_compatible


class Compatibility(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "stage.basalt"

    def payload(self, flags=b"", *, name="DeepSeek-V4.1-Flash-1214"):
        metadata = json.dumps({"arch": "deepseek41", "name": name}).encode()
        header = HEADER.pack(b"BASALTMF", 3, 1, HEADER_BYTES + len(metadata), b"")
        section = ENTRY.pack(b"meta", HEADER_BYTES, len(metadata), hashlib.sha256(metadata).digest(), flags)
        return (header + section).ljust(HEADER_BYTES, b"\0") + metadata

    def test_only_version_changes(self):
        original = self.payload()
        self.path.write_bytes(original)
        make_compatible(self.path, hashlib.sha256(original).hexdigest())
        self.assertEqual(self.path.read_bytes(), original[:8] + struct.pack("<I", 2) + original[12:])

    def test_multipart_or_wrong_checksum_leaves_copy_untouched(self):
        for original, digest in (
            (self.payload(flags=b"\x01"), None),
            (self.payload(name="DeepSeek-V4.1-Flash-1017"), None),
            (self.payload(), "0" * 64),
        ):
            with self.subTest(digest=digest):
                self.path.write_bytes(original)
                with self.assertRaises(ValueError):
                    make_compatible(self.path, digest or hashlib.sha256(original).hexdigest())
                self.assertEqual(self.path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
