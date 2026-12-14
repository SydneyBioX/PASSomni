"""Download the PASSomni open-edition model files into backend/params/models.

Usage (from the app folder):

    python download_models.py                 # download from the GitHub Release
    python download_models.py --zip FILE.zip  # use a ZIP you downloaded yourself

The ZIP is the release asset PASSomni-open-models-<version>.zip. Every file is
checked against the SHA-256 checksum below before it is installed.
"""

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "v1.0.0"
ASSET = f"PASSomni-open-models-{VERSION}.zip"
URL = f"https://github.com/SydneyBioX/PASSomni/releases/download/{VERSION}/{ASSET}"
TARGET = Path(__file__).resolve().parent / "backend" / "params" / "models"

# Path inside params/models -> (SHA-256, size in bytes)
FILES = {
    "Intensity/Thigh/cycling.pt": ("d1b1d2cf42485af241fea6c833567c565e4d130c2b7589a3deee0fe57a09fa51", 44667),
    "Intensity/Thigh/running.pt": ("edf3cc658fd03ee61670a5644a353af5e44296f5f6ae6f4c11360394eca1f036", 44667),
    "Intensity/Thigh/sitting.pt": ("f1fe624c3e99b9a9c0e67374e671751fbb866f9ce5352ad031bec7a3aa280227", 44667),
    "Intensity/Thigh/stair_walking.pt": ("8d8e892cb18bb708e5e42fccd7a50f34c76f5159484dd3b0a2bc6b66aee7e7ed", 44727),
    "Intensity/Thigh/standing.pt": ("73d46b7c4267a1cad76ac7ad2eb44bbc623ff8f78da3b23349c0d50f72af9b21", 44677),
    "Intensity/Thigh/walking.pt": ("35fce4e38a296782874f71caafee6959875bec83606f02ac1449916e50a6a504", 44667),
    "Intensity/Wrist/cycling.pt": ("6b42ea3960ab37a812f210c3ac7545a02fc587e579a47f52e56d0670c8d528ba", 44667),
    "Intensity/Wrist/running.pt": ("7391be668780f875d8e8e846bb9ae74380284c4f90f3917ea117c1256712393d", 44667),
    "Intensity/Wrist/sitting.pt": ("6ce34b38658576df9371d905d9304af32729b586ba7c49f3e080527f6fbeb3e6", 44667),
    "Intensity/Wrist/stair_walking.pt": ("3ec4088bc24c6f712e839bb31f3883e4975e35267a2b1db6698f8032cf888baf", 44727),
    "Intensity/Wrist/standing.pt": ("62b59e7ee0a7160936cc17a89095120dd93940909e890eaff117132ede4649fe", 44677),
    "Intensity/Wrist/walking.pt": ("15a100f7ce44799767718739d136f6d1177acd71c53cee9e1d4b80741ad2f8a6", 44667),
    "Thigh/Sydney_Thigh_inference.ckpt": ("a96958ff3ebc5eca07f22006fca2a230b44472971b0a9501c958bf9b987f69e5", 304594433),
    "Wrist/Capture24_Wrist_inference.ckpt": ("720a3c15c2399fad7d5834753534cb58df0031462d728c9fe07f7fabb6043139", 304592443),
    "Wrist/Sydney_Wrist_inference.ckpt": ("06964230162e8be802ba1a21b0ad8d81015c7c8e3022610369b2053a028fca3e", 304594433),
    "stepcount/wrapped_ssl_model.joblib.lzma": ("cc1c68c5596368a7bbaea3d7bfe86a9d4fdb45ad8f392ad5b2a2fd65c7a12b89", 40939198),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def installed_ok():
    return all((TARGET / name).is_file() and (TARGET / name).stat().st_size == size
               for name, (_, size) in FILES.items())


def download(url, destination):
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as response, open(destination, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        for block in iter(lambda: response.read(1 << 20), b""):
            out.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()


def install_from_zip(zip_path):
    with zipfile.ZipFile(zip_path) as archive:
        names = {Path(n).as_posix(): n for n in archive.namelist() if not n.endswith("/")}
        for name, (expected, size) in FILES.items():
            member = next((n for p, n in names.items() if p.endswith("models/" + name) or p == name), None)
            if member is None:
                sys.exit(f"Missing from ZIP: {name}")
            destination = TARGET / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_suffix(destination.suffix + ".part")
            with archive.open(member) as source, open(partial, "wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
            actual = sha256(partial)
            if actual != expected or partial.stat().st_size != size:
                partial.unlink()
                sys.exit(f"Checksum mismatch for {name}: expected {expected}, got {actual}")
            partial.replace(destination)
            print(f"  ok  {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", type=Path, help="Use a downloaded copy of the model ZIP")
    parser.add_argument("--force", action="store_true", help="Reinstall even if files exist")
    args = parser.parse_args()

    if installed_ok() and not args.force:
        print(f"Model files are already installed in {TARGET}")
        return
    if args.zip:
        install_from_zip(args.zip)
    else:
        with tempfile.TemporaryDirectory() as folder:
            zip_path = Path(folder) / ASSET
            download(URL, zip_path)
            install_from_zip(zip_path)
    print(f"Installed {len(FILES)} model files in {TARGET}")


if __name__ == "__main__":
    main()
