"""Download public upstream weights and record local SHA-256 fingerprints."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile, is_zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    manifest = json.loads((ROOT / "models/manifest.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="*", default=list(manifest))
    args = parser.parse_args()
    failed = False
    for name in args.model:
        if name not in manifest:
            parser.error(f"Unknown model {name}")
        entry = manifest[name]
        path = ROOT / entry["path"]
        try:
            if not path.exists():
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    download = Path(tmp) / "download"
                    payload = Path(tmp) / path.name
                    if name == "shuttle":
                        import gdown

                        if not gdown.download(id=entry["url"].split("/")[-2], output=str(download)):
                            raise OSError("Google Drive did not return the checkpoint archive")
                        with ZipFile(download) as archive:
                            checkpoint, = [key for key in archive.namelist()
                                           if Path(key).name == path.name]
                            with archive.open(checkpoint) as source, payload.open("wb") as out:
                                shutil.copyfileobj(source, out)
                    else:
                        with urlopen(Request(entry["url"], headers={"User-Agent": "Day18"}), timeout=60) as response:
                            with payload.open("wb") as out:
                                shutil.copyfileobj(response, out)
                    if not is_zipfile(payload):
                        raise ValueError("Expected a PyTorch ZIP checkpoint")
                    if entry.get("sha256") and digest(payload) != entry["sha256"]:
                        raise ValueError("Upstream checksum mismatch")
                    payload.replace(path)
            if not is_zipfile(path):
                raise ValueError("Existing checkpoint is invalid")
            sha = digest(path)
            if entry.get("sha256") and sha != entry["sha256"]:
                raise ValueError("Upstream checksum mismatch")
            print(f"{name}: {path.relative_to(ROOT)} sha256={sha}")
        except Exception as exc:
            failed = True
            print(f"{name}: {exc}. Download from {entry['url']} and place {path.name} in models/.")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
