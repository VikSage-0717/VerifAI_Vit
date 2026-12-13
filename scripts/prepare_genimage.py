"""Create a format-matched GenImage split for the B-Free-inspired experiment.

This script does not create B-Free's self-conditioned image pairs. It converts
both GenImage labels to the same JPEG format and quality, then makes a
deterministic train/validation split from the official training images. The
official GenImage validation images become the seen-generator test set.
"""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = False
_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def image_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*") if path.suffix.lower() in _EXTENSIONS)


def split_name(path: Path, validation_percent: int) -> str:
    digest = hashlib.sha256(path.as_posix().encode("utf-8")).digest()[0] % 100
    return "val" if digest < validation_percent else "train"


def save_as_matched_jpeg(source: Path, destination: Path, quality: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image.convert("RGB").save(destination, "JPEG", quality=quality, subsampling=0, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="One GenImage generator directory, e.g. data/raw/genimage/Stable Diffusion V1.4")
    parser.add_argument("--output", required=True, type=Path, help="New output directory; it must not already exist")
    parser.add_argument("--jpeg-quality", type=int, default=95, choices=range(1, 101), metavar="1-100")
    parser.add_argument("--validation-percent", type=int, default=10, choices=range(1, 50))
    parser.add_argument("--limit-per-class", type=int, default=0, help="Use this many files per label per source split; 0 keeps all files")
    args = parser.parse_args()

    expected = {
        "train": {"ai": args.source / "train" / "ai", "nature": args.source / "train" / "nature"},
        "val": {"ai": args.source / "val" / "ai", "nature": args.source / "val" / "nature"},
    }
    missing = [str(path) for classes in expected.values() for path in classes.values() if not path.is_dir()]
    if missing:
        raise SystemExit("GenImage source is incomplete. Missing:\n- " + "\n- ".join(missing))
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")

    records, skipped = [], []
    label_map = {"ai": "fake", "nature": "real"}
    try:
        for source_split, classes in expected.items():
            for source_label, folder in classes.items():
                paths = image_files(folder)
                if args.limit_per_class:
                    paths = paths[:args.limit_per_class]
                for source_path in tqdm(paths, desc=f"{source_split}/{source_label}"):
                    if source_split == "train":
                        destination_split = split_name(source_path.relative_to(args.source), args.validation_percent)
                    else:
                        destination_split = "test_seen"
                    digest = hashlib.sha256(source_path.as_posix().encode("utf-8")).hexdigest()[:12]
                    destination = args.output / destination_split / label_map[source_label] / f"{digest}.jpg"
                    try:
                        save_as_matched_jpeg(source_path, destination, args.jpeg_quality)
                        records.append({"source": str(source_path), "output": str(destination), "split": destination_split, "label": label_map[source_label]})
                    except (OSError, ValueError) as error:
                        skipped.append({"source": str(source_path), "error": str(error)})
    except KeyboardInterrupt:
        raise SystemExit("Preparation cancelled. Remove the partial output directory before retrying.")

    counts = {}
    for record in records:
        key = f"{record['split']}/{record['label']}"
        counts[key] = counts.get(key, 0) + 1
    manifest = {
        "method": "B-Free-inspired GenImage preprocessing; uniform JPEG re-encoding only",
        "source": str(args.source),
        "jpeg_quality": args.jpeg_quality,
        "validation_percent": args.validation_percent,
        "counts": counts,
        "skipped": skipped,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    if skipped:
        print(f"Warning: skipped {len(skipped)} unreadable images. Details are in manifest.json.")


if __name__ == "__main__":
    main()
