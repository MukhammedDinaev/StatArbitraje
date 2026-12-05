"""Install or verify the public DEV snapshot with the Python standard library."""
import argparse
import hashlib
import http.client
import json
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "pm2-dev-v1"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, archive, size):
    failures = 0
    with archive.open("wb") as out:
        while out.tell() < size:
            start = out.tell()
            end = min(start + 16 * 1024**2, size) - 1
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            try:
                with urllib.request.urlopen(request, timeout=30) as source:
                    if source.status == 206:
                        if source.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                            raise ValueError("Unexpected HTTP Content-Range")
                    elif start == 0 and source.status == 200:
                        end = size - 1
                    else:
                        raise ValueError("Server did not honor the requested offset")
                    while out.tell() <= end:
                        block = source.read(min(256 * 1024, end + 1 - out.tell()))
                        if not block:
                            raise EOFError("Incomplete HTTP response")
                        out.write(block)
                failures = 0
            except (OSError, EOFError, http.client.IncompleteRead) as exc:
                failures = failures + 1 if out.tell() == start else 0
                if failures >= 4:
                    raise
                print(f"Retrying at byte {out.tell()} ({type(exc).__name__})", flush=True)
                time.sleep(2**failures)


def install(manifest, verify_only):
    DEST.mkdir(parents=True, exist_ok=True)
    for name, asset in manifest["assets"].items():
        members = asset["files"]
        missing = [path for path, digest in members.items()
                   if not (DEST / path).is_file() or sha256(DEST / path) != digest]
        if not missing:
            print(f"OK {name}", flush=True)
            continue
        if verify_only:
            raise SystemExit(f"Missing or different input: {missing[0]}")
        print(f"Downloading {name} ({asset['bytes'] / 2**20:.1f} MiB)", flush=True)
        with tempfile.TemporaryDirectory(prefix=".download-", dir=DEST) as tmp:
            archive = Path(tmp) / name
            url = f"https://github.com/{manifest['repository']}/releases/download/{manifest['tag']}/{name}"
            download(url, archive, asset["bytes"])
            if sha256(archive) != asset["sha256"]:
                raise SystemExit(f"Archive checksum mismatch: {name}")
            with zipfile.ZipFile(archive) as z:
                if sorted(z.namelist()) != sorted(members):
                    raise SystemExit(f"Unexpected archive members: {name}")
                for rel in missing:
                    target = DEST / rel
                    if not target.resolve().is_relative_to(DEST.resolve()):
                        raise SystemExit(f"Unexpected destination: {rel}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    stage = Path(tmp) / "member"
                    with z.open(rel) as source, stage.open("wb") as out:
                        shutil.copyfileobj(source, out, length=1024 * 1024)
                    if sha256(stage) != members[rel]:
                        raise SystemExit(f"Input checksum mismatch: {rel}")
                    stage.replace(target)
    print(f"Verified DEV snapshot: {DEST}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check all local input hashes offline")
    args = parser.parse_args()
    install(json.loads((ROOT / "reference" / "pm2-dev-inputs.json").read_text()), args.verify_only)
