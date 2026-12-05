"""Install or verify the public DEV snapshot with the Python standard library."""
import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "pm2-dev-v1"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
            with urllib.request.urlopen(url, timeout=180) as source, archive.open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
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
