"""Build the five-class Construction-PPE pilot and a portable YOLO archive."""

import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import BytesIO
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import yaml
from PIL import Image


CLASSES = ("person", "helmet", "no_helmet", "vest", "no_vest")
SPLITS = ("train", "val")
EDGE_TOLERANCE = Decimal("0.00001")
ATTRIBUTION = """# ppe_v1 · Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026
# https://docs.ultralytics.com/datasets/detect/construction-ppe/
# CC BY 4.0 · https://creativecommons.org/licenses/by/4.0/
# Adaptation: five classes selected and reindexed, rounded box edges clipped to the image.
"""


def class_mapping(config):
    names = {name.lower(): index for index, name in config["names"].items()}
    return {names[name]: new_id for new_id, name in enumerate(CLASSES)}


def convert_labels(text, source_ids, mapping):
    """Return YOLO rows and original line numbers of boxes adjusted for rounding."""
    output, adjusted = [], []
    seen = set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            category, *coordinates = line.split()
            source_id = int(category)
            x, y, width, height = map(Decimal, coordinates)
        except (ValueError, InvalidOperation) as error:
            raise ValueError(f"Row {number} unreadable: {line}") from error

        values = (x, y, width, height)
        if source_id not in source_ids or not all(v.is_finite() and 0 <= v <= 1 for v in values):
            raise ValueError(f"Row {number} has an invalid class or coordinate: {line}")
        if width <= 0 or height <= 0:
            raise ValueError(f"Row {number} is an empty box: {line}")
        if source_id not in mapping:
            continue

        left, top = x - width / 2, y - height / 2
        right, bottom = x + width / 2, y + height / 2
        overflow = max(-left, -top, right - 1, bottom - 1)
        if overflow > EDGE_TOLERANCE:
            raise ValueError(f"Row {number} lies outside the image: {line}")
        if overflow > 0:
            left, top = max(left, 0), max(top, 0)
            right, bottom = min(right, 1), min(bottom, 1)
            values = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
            coordinates = [format(v, "f") for v in values]
            adjusted.append(number)

        target_id = mapping[source_id]
        if (target_id, values) in seen:
            raise ValueError(f"Row {number} is a duplicate box: {line}")
        seen.add((target_id, values))
        output.append(f"{target_id} {' '.join(coordinates)}\n")
    return "".join(output).encode("ascii"), adjusted


def image_signature(image):
    """Use the same low-frequency and gradient hashes as the SHEL5K notebook."""
    basis = np.cos(np.arange(8)[:, None] * (np.arange(32) + 0.5) * np.pi / 32)
    gray = image.convert("L")
    pixels = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    frequencies = (basis @ pixels @ basis.T).ravel()[1:]
    phash = np.packbits(frequencies > np.median(frequencies)).tobytes()
    small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    dhash = np.packbits(small[:, 1:] > small[:, :-1]).tobytes()
    return int.from_bytes(phash, "big"), int.from_bytes(dhash, "big"), log(image.width / image.height)


def similar_pairs(signatures):
    pairs = []
    for train_name, (p, d, aspect) in signatures["train"].items():
        for val_name, (other_p, other_d, other_aspect) in signatures["val"].items():
            if abs(aspect - other_aspect) > 0.065:
                continue
            p_distance = (p ^ other_p).bit_count()
            d_distance = (d ^ other_d).bit_count()
            if p_distance <= 5 and d_distance <= 8:
                pairs.append([train_name, val_name, p_distance, d_distance])
    return pairs


def source_inventory(source):
    manifest = (source / "manifest.jsonl").read_bytes()
    records = [json.loads(line) for line in manifest.splitlines() if line.strip()]
    names = [row["file"] for row in records]
    if len(names) != len(set(names)) or any(row["split"] not in SPLITS for row in records):
        raise ValueError("The manifest has a duplicate file or an unexpected split.")
    for split in SPLITS:
        expected = {row["file"] for row in records if row["split"] == split}
        images = {p.name for p in (source / "images" / split).glob("*.jpg")}
        labels = {p.name for p in (source / "labels" / split).glob("*.txt")}
        if not expected or images != expected or labels != {Path(name).stem + ".txt" for name in expected}:
            raise ValueError(f"{split} images, labels and manifest do not match.")
    return sorted(records, key=lambda row: (row["split"], row["file"])), sha256(manifest).hexdigest()


def prepare_dataset(source, destination):
    """Check the source before publishing a new directory. Reuse an identical build."""
    config = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8"))
    mapping = class_mapping(config)
    rows, source_hash = source_inventory(source)
    target_config = {
        "train": "images/train", "val": "images/val",
        "nc": len(CLASSES), "names": dict(enumerate(CLASSES)),
    }
    yaml_bytes = (ATTRIBUTION + yaml.safe_dump(target_config, sort_keys=False)).encode("utf-8")
    signatures = {split: {} for split in SPLITS}
    hashes = {"data.yaml": sha256(yaml_bytes).hexdigest()}
    image_hashes = set()
    samples = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".ppe-build-") as temp:
        staging = Path(temp) / destination.name
        existing = destination.exists()
        if not existing:
            for split in SPLITS:
                for folder in ("images", "labels"):
                    (staging / folder / split).mkdir(parents=True)
            (staging / "data.yaml").write_bytes(yaml_bytes)

        for row in rows:
            split, filename = row["split"], row["file"]
            image_key = f"images/{split}/{filename}"
            label_key = f"labels/{split}/{Path(filename).stem}.txt"
            data = (source / image_key).read_bytes()
            digest = sha256(data).hexdigest()
            if digest != row["sha256"] or digest in image_hashes:
                raise ValueError(f"{image_key}: SHA-256 mismatch or duplicate image.")
            image_hashes.add(digest)
            with Image.open(BytesIO(data)) as image:
                if image.format != "JPEG" or image.size != (
                    row.get("width", image.width), row.get("height", image.height)
                ):
                    raise ValueError(f"{image_key}: format or size mismatch.")
                signatures[split][filename] = image_signature(image)

            original = (source / label_key).read_bytes()
            if len([line for line in original.splitlines() if line.strip()]) != row["annotations"]:
                raise ValueError(f"{label_key}: source box count differs from the manifest.")
            try:
                labels, adjusted = convert_labels(original.decode("utf-8"), config["names"], mapping)
            except ValueError as error:
                raise ValueError(f"{label_key} · {error}") from error
            counts = Counter(CLASSES[int(line.split()[0])] for line in labels.splitlines())
            samples.append({
                "split": split, "file": filename, "counts": dict(counts),
                "source_label_sha256": sha256(original).hexdigest(), "adjusted_rows": adjusted,
            })
            hashes[image_key] = digest
            hashes[label_key] = sha256(labels).hexdigest()
            if not existing:
                (staging / image_key).write_bytes(data)
                (staging / label_key).write_bytes(labels)

        report = {
            "version": destination.name, "source": source.name,
            "source_manifest_sha256": source_hash,
            "class_mapping": {str(key): value for key, value in mapping.items()},
            "classes": list(CLASSES), "samples": samples,
            "similar_train_val_pairs": similar_pairs(signatures), "sha256": hashes,
        }
        if existing:
            saved = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
            if saved != report:
                raise ValueError("Source or configuration changed. Choose a new version folder.")
            actual = {p.relative_to(destination).as_posix() for folder in ("images", "labels")
                      for p in (destination / folder).rglob("*") if p.is_file() and p.suffix != ".cache"}
            if actual != hashes.keys() - {"data.yaml"}:
                raise ValueError("The prepared image or label list changed.")
            for key, checksum in hashes.items():
                if sha256((destination / key).read_bytes()).hexdigest() != checksum:
                    raise ValueError(f"{key} differs from the previously prepared copy.")
        else:
            (staging / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            staging.rename(destination)
    return report


def export_zip(dataset, report):
    """Create a reproducible ZIP with only data.yaml, images/ and labels/ at its root."""
    if report["similar_train_val_pairs"]:
        raise ValueError("Similar frames across train and validation. Review the pairs first.")
    archive = dataset.with_suffix(".zip")
    hashes = report["sha256"]
    with TemporaryDirectory(dir=dataset.parent, prefix=".ppe-zip-") as temp:
        new_zip = Path(temp) / archive.name
        if not archive.exists():
            with ZipFile(new_zip, "w") as bundle:
                for key in sorted(hashes):
                    info = ZipInfo(key)
                    info.external_attr = 0o100644 << 16
                    if not key.endswith(".jpg"):
                        info.compress_type = ZIP_DEFLATED
                    bundle.writestr(info, (dataset / key).read_bytes())
        candidate = new_zip if new_zip.exists() else archive
        with ZipFile(candidate) as bundle:
            if sorted(bundle.namelist()) != sorted(hashes):
                raise ValueError("Archive content differs from the manifest.")
            for key, checksum in hashes.items():
                if sha256(bundle.read(key)).hexdigest() != checksum:
                    raise ValueError(f"File digest differs inside the ZIP: {key}")
        if candidate == new_zip:
            archive.hardlink_to(new_zip)
    return archive
