"""Restore the public Windows demo environments or the optional offline installers."""

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
RELEASE = "https://github.com/gengx-prog/DSCI550-Demo/releases/download/v1.0.0"
KIT = "Numerai_Baseline_Q79_Run_Kit/Numerai_Run_Kit"
FOLDERS = {
    "runtime": (f"{KIT}/.venv", "周二现场演示/支持文件/runtime", "周二现场演示_五步流程/support/runtime"),
    "installers": tuple(f"{KIT}/{name}" for name in ("offline_wheels", "cuda_wheel", "installers")),
}


def open_asset(name, local):
    if local is not None:
        return (local / name).open("rb")
    return urlopen(f"{RELEASE}/{name}", timeout=120)


def assemble(group, local, output):
    prefix = f"windows-offline-{group}"
    with open_asset(f"{prefix}.sha256", local) as source:
        lines = source.read().decode("utf-8-sig").splitlines()
    if not lines:
        raise ValueError("Empty SHA-256 manifest")
    with output.open("wb") as archive:
        for number, line in enumerate(lines, 1):
            expected_name = f"{prefix}.zip.{number:03d}"
            parts = line.split()
            if len(parts) != 2 or parts[1] != expected_name or not re.fullmatch(r"[a-fA-F0-9]{64}", parts[0]):
                raise ValueError(f"Invalid manifest entry {number} for {prefix}")
            print(f"Reading {expected_name} ({number}/{len(lines)})", flush=True)
            digest = hashlib.sha256()
            with open_asset(expected_name, local) as source:
                while chunk := source.read(4 * 1024 * 1024):
                    digest.update(chunk)
                    archive.write(chunk)
            if digest.hexdigest() != parts[0].lower():
                raise ValueError(f"SHA-256 mismatch for {expected_name}")


def restore(group, local, root):
    with tempfile.TemporaryDirectory(prefix="dsci550-windows-") as temporary:
        bundle = Path(temporary) / "windows.zip"
        assemble(group, local, bundle)
        prefixes = FOLDERS[group]
        with ZipFile(bundle) as archive:
            for entry in archive.infolist():
                path = PurePosixPath(entry.filename)
                if (path.is_absolute() or ".." in path.parts or "\\" in entry.filename
                        or ":" in entry.filename or not any(
                            path == PurePosixPath(prefix) or PurePosixPath(prefix) in path.parents
                            for prefix in prefixes)):
                    raise ValueError(f"Unexpected release path: {entry.filename}")
            for entry in archive.infolist():
                target = root / entry.filename
                if not target.resolve().is_relative_to(root.resolve()):
                    raise ValueError(f"Path outside project: {target}")
                if entry.is_dir():
                    target.mkdir(exist_ok=True, parents=True)
                    continue
                target.parent.mkdir(exist_ok=True, parents=True)
                with archive.open(entry) as source:
                    if target.exists():
                        with target.open("rb") as current:
                            while chunk := source.read(1024 * 1024):
                                if current.read(len(chunk)) != chunk:
                                    raise ValueError(f"Existing file differs: {target}")
                            if current.read(1):
                                raise ValueError(f"Existing file differs: {target}")
                        continue
                    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as dest:
                        partial = Path(dest.name)
                    try:
                        with partial.open("wb") as dest:
                            shutil.copyfileobj(source, dest, 1024 * 1024)
                        if os.name == "nt":
                            partial.rename(target)
                        else:
                            os.link(partial, target)
                    finally:
                        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", default="runtime", choices=(*FOLDERS, "all"))
    parser.add_argument("--assets-dir", type=Path, help="Use previously downloaded parts and SHA-256 files.")
    args = parser.parse_args()
    for group in FOLDERS if args.group == "all" else [args.group]:
        restore(group, args.assets_dir, ROOT)
        print(f"Restored {group}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
