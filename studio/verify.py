"""Check studio downloads with Python 3.11+ without importing Blender."""
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_glb(path):
    with path.open("rb") as stream:
        magic, version, size, length, kind = struct.unpack("<4sIII4s", stream.read(20))
        if (magic, version, size, kind) != (b"glTF", 2, path.stat().st_size, b"JSON"):
            raise ValueError("invalid glTF 2.0 header")
        if length > size - 28:
            raise ValueError("invalid JSON chunk length")
        doc = json.loads(stream.read(length))
        binary_size, tag = struct.unpack("<I4s", stream.read(8))
        if tag != b"BIN\0" or stream.tell() + binary_size != size:
            raise ValueError("invalid binary chunk")
        if not doc.get("meshes") or len(doc.get("buffers", [])) != 1:
            raise ValueError("missing mesh or unexpected buffer count")
        if any("uri" in entry for entry in doc["buffers"] + doc.get("images", [])):
            raise ValueError("expected embedded data")
        if not 0 <= binary_size - doc["buffers"][0]["byteLength"] <= 3:
            raise ValueError("inconsistent buffer length")


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    failures = 0
    for name, details in manifest.items():
        path = ROOT / name
        try:
            if path.stat().st_size != details["bytes"]:
                raise ValueError("size mismatch")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != details["sha256"]:
                    raise ValueError("SHA-256 mismatch")
            if path.suffix == ".glb":
                check_glb(path)
        except (OSError, ValueError, KeyError, struct.error) as error:
            print(f"{name}: {error}", file=sys.stderr)
            failures += 1
    print(f"{len(manifest) - failures}/{len(manifest)} files verified")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
