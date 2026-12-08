"""Restore the demo's exact local Numerai inputs. Requires Python 3.10+."""

import argparse
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
KIT = Path("Numerai_Baseline_Q79_Run_Kit/Numerai_Run_Kit")
THREE = Path("周二现场演示/支持文件/模型")
FIVE = Path("周二现场演示_五步流程")
RAW = Path("Baseline/data/raw/v6.0")
FIVE_DATA = FIVE / "support/data/v6.0"
EXAMPLES = tuple(base / "examples" for base in (KIT, THREE, FIVE / "support/models"))
HEADERS = {"User-Agent": "numerai-classroom-repro/1.0"}
BLOCK = 4 * 1024 * 1024


@dataclass(frozen=True)
class Snapshot:
    filename: str
    size: int
    sha256: str
    folders: tuple[Path, ...]
    dataset: str | None = None
    round_number: int | None = None


# The kit's SHA256.json and the original round-1414 capture pin these hashes.
SNAPSHOTS = {
    "features": Snapshot("features.json", 47870,
        "ee6c00bc9d5cb78aaab986630138512945301a3c588865ad61da5d0dea5ff634",
        (KIT / RAW, FIVE_DATA, KIT / "Baseline/results/xinchen_baseline_20261030/data_provenance"),
        "v6.0/features.json"),
    "train": Snapshot("train.parquet", 2176263434,
        "ac81951d1ff5925475e015d83d1252483e9c84d60f6963b2fdae7a197210bca0",
        (KIT / RAW, FIVE_DATA), "v6.0/train.parquet"),
    "validation": Snapshot("validation.parquet", 1403497726,
        "6336b47e6f72662029cda39104e32804c4f806174130ea81d6a8850dc1afa5c1",
        (KIT / RAW, FIVE_DATA), "v6.0/validation.parquet"),
    "validation-day": Snapshot("validation.parquet", 4252448,
        "966163380acf4741f608b4a137b656b345b4efbbae2c7463b5da5bf2f920f35b",
        (THREE / RAW,)),
    "round1399": Snapshot("round1399.parquet", 4415057,
        "eb3804799fc2ee904c9058bf2b6f1114bfb2d50c7b802e430a4e8f831827af1e",
        EXAMPLES, "v6.0/live.parquet", 1399),
    "round1414": Snapshot("round_1414.parquet", 4373912,
        "8259c3d2ba6d0bf88a1fa1f9c6f5a5ee995f470482bb8395b18a5bc1a02885f1",
        (FIVE / "outputs/live",), "v6.0/live.parquet", 1414),
    "gpu-reference": Snapshot("expected_q79_round1399.csv", 204700,
        "7481e5675d21dc8cf7064f9b0b1a887c899ab87499b8bbab06e9310db09c732c",
        EXAMPLES),
}


def verify(path, spec):
    size = path.stat().st_size
    if size != spec.size:
        raise ValueError(f"{path.name}: expected {spec.size:,} bytes, got {size:,}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            digest.update(block)
    if digest.hexdigest() != spec.sha256:
        raise ValueError(f"{path.name}: expected SHA-256 {spec.sha256}, got {digest.hexdigest()}")


def download(spec, staged):
    query = """query($file: String!, $round: Int) {
        dataset(filename: $file, round: $round, tournament: 8)
    }"""
    variables = {"file": spec.dataset, "round": spec.round_number}
    request = Request("https://api-tournament.numer.ai",
                      data=json.dumps({"query": query, "variables": variables}).encode(),
                      headers={**HEADERS, "Content-Type": "application/json", "Accept": "application/json"})
    with urlopen(request, timeout=45) as response:
        result = json.load(response)
    url = (result.get("data") or {}).get("dataset")
    if not url or urlsplit(url).scheme != "https":
        messages = [err["message"] for err in result.get("errors", [])]
        raise ValueError("Numerai API: " + (", ".join(messages) or "file unavailable"))
    print(f"Downloading {spec.filename} from Numerai ...", flush=True)
    with urlopen(Request(url, headers=HEADERS), timeout=180) as response:
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != spec.size:
            raise ValueError(f"Numerai serves {int(length):,} bytes; the demo requires {spec.size:,}")
        with staged.open("xb") as out:
            shutil.copyfileobj(response, out, BLOCK)
    verify(staged, spec)


def publish(staged, dest, spec):
    # Both operations require an absent destination. Concurrent restores may
    # safely finish the same file first.
    try:
        if os.name == "nt":
            staged.rename(dest)
        else:
            os.link(staged, dest)
    except FileExistsError:
        verify(dest, spec)
    print(f"Restored {dest.relative_to(ROOT)}")


def install(source, dest, spec):
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Use a separate staging file so editing a restored copy cannot change a
    # user's input archive or an input used by another demonstration.
    with TemporaryDirectory(dir=dest.parent) as scratch:
        staged = Path(scratch) / dest.name
        shutil.copyfile(source, staged)
        verify(staged, spec)
        publish(staged, dest, spec)


def restore_day(dest, source_dir, spec):
    full = SNAPSHOTS["validation"]
    paths = [ROOT / folder / full.filename for folder in full.folders]
    if source_dir:
        paths += [source_dir / full.filename, *(source_dir / folder / full.filename for folder in full.folders)]
    source = next((p for p in paths if p.is_file() and p.stat().st_size == full.size), None)
    if source is None:
        raise ValueError("The three-step demo needs the 2023-01-06 slice. Supply the original full "
                         "validation snapshot or the original validation-day.parquet via --source-dir.")
    try:
        import pyarrow
        import pyarrow.parquet as pq
    except ImportError:
        raise ValueError("Install pyarrow==25.0.1 in this Python environment to recreate the one-day slice.") from None
    if pyarrow.__version__ != "25.0.1":
        raise ValueError("Use pyarrow==25.0.1 to recreate the archived one-day Parquet byte for byte.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as scratch:
        staged = Path(scratch) / spec.filename
        table = pq.read_table(source, filters=[("date", "=", "2023-01-06")])
        pq.write_table(table, staged)
        verify(staged, spec)
        publish(staged, dest, spec)


def restore(name, source_dir, check):
    spec = SNAPSHOTS[name]
    relative = [folder / spec.filename for folder in spec.folders]
    targets = [ROOT / path for path in relative]
    missing = []
    source = None
    for dest in targets:
        if dest.exists():
            verify(dest, spec)
            source = dest
        else:
            missing.append(dest)
    if not missing:
        print(f"Verified {spec.filename} ({len(targets)} locations)")
        return
    if check:
        raise ValueError("Missing " + ", ".join(str(p.relative_to(ROOT)) for p in missing))
    if source is None and source_dir:
        flat_name = "validation-day.parquet" if name == "validation-day" else spec.filename
        candidates = [source_dir / flat_name, *(source_dir / path for path in relative)]
        source = next((p for p in candidates if p.is_file()), None)
        if source is not None:
            verify(source, spec)
    if source is not None:
        for dest in missing:
            install(source, dest, spec)
        return
    if name == "validation-day":
        restore_day(missing[0], source_dir, spec)
        return
    if spec.dataset is None:
        raise ValueError("The reference CSV comes from the original GPU run. "
                         "Supply an existing project copy with --source-dir.")
    first = missing[0]
    first.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=first.parent) as scratch:
        staged = Path(scratch) / spec.filename
        download(spec, staged)
        publish(staged, first, spec)
    for dest in missing[1:]:
        install(first, dest, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=SNAPSHOTS, metavar="INPUT",
                        help="restore selected inputs: " + ", ".join(SNAPSHOTS))
    parser.add_argument("--source-dir", type=Path,
                        help="authorized local copy of the files, flat or in the original directory layout")
    parser.add_argument("--check", action="store_true", help="verify all selected paths without changing files")
    args = parser.parse_args()
    if args.source_dir and not args.source_dir.is_dir():
        parser.error("--source-dir must be an existing directory")
    failed = False
    for name in dict.fromkeys(args.only or SNAPSHOTS):
        try:
            restore(name, args.source_dir, args.check)
        except (OSError, ValueError, HTTPException) as err:
            print(f"[{name}] {err}", file=sys.stderr)
            failed = True
    if failed and not args.check:
        print("For an unavailable or changed snapshot, use --source-dir with your matching local archive. "
              "Existing files with mismatched content must be moved aside before retrying.", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
