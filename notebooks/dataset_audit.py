"""Read-only image and bounding box inspection shared by the notebooks."""

from itertools import cycle
from math import isfinite
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from matplotlib.patches import Patch, Rectangle
from PIL import Image


IMAGE_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
IMAGE_COLUMNS = ["path", "file", "split", "width", "height", "format", "bytes"]
BOX_COORDS = ["xmin", "ymin", "xmax", "ymax"]
BOX_COLUMNS = ["path", "file", "split", "class", "row", *BOX_COORDS]
ISSUE_COLUMNS = ["Split", "File", "Check", "Detail"]


def scan_images(folder, split):
    """Read file sizes and image headers for one directory."""
    images, issues = [], []
    for path in sorted(folder.iterdir()):
        suffix = path.suffix.lower()
        if suffix not in IMAGE_FORMATS or not path.is_file():
            continue

        size_bytes = path.stat().st_size
        try:
            with Image.open(path) as image:
                width, height = image.size
                image_format = image.format
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            issues.append((split, path.name, "Image header unreadable", str(error)))
            width, height, image_format = None, None, None

        if image_format and image_format != IMAGE_FORMATS[suffix]:
            issues.append((split, path.name, "Extension and format differ", f"{suffix} / {image_format}"))
        images.append((path, path.name, split, width, height, image_format, size_bytes))
    return pd.DataFrame(images, columns=IMAGE_COLUMNS), issues


def _read_voc(label_path, image):
    root = ElementTree.parse(label_path).getroot()
    boxes, issues = [], []
    filename = root.findtext("filename")
    if filename != image.file:
        issues.append(("XML file name differs", filename))

    try:
        size = tuple(int(root.findtext(f"size/{axis}")) for axis in ("width", "height"))
        if min(size) <= 0:
            raise ValueError("Sizes must be positive")
        if pd.notna(image.width) and size != (image.width, image.height):
            issues.append(("XML and image size differ", f"{size} / {(image.width, image.height)}"))
    except (TypeError, ValueError) as error:
        issues.append(("Invalid XML size", str(error)))

    for row, obj in enumerate(root.findall("object"), 1):
        class_name = (obj.findtext("name") or "").strip()
        try:
            coordinates = tuple(float(obj.findtext(f"bndbox/{key}")) for key in BOX_COORDS)
            if not class_name or not all(isfinite(value) for value in coordinates):
                raise ValueError("A class name and finite box coordinates are required")
        except (TypeError, ValueError) as error:
            issues.append(("Invalid VOC box", f"Object {row} · {error}"))
            continue
        boxes.append((class_name, row, *coordinates))
    return boxes, issues


def _read_yolo(label_path, image, class_names):
    boxes, issues = [], []
    image_width = float(image.width) if pd.notna(image.width) else float("nan")
    image_height = float(image.height) if pd.notna(image.height) else float("nan")
    with label_path.open(encoding="utf-8") as stream:
        for row, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                class_id, *values = line.split()
                class_name = class_names[int(class_id)]
                x, y, width, height = map(float, values)
                if not all(isfinite(value) for value in (x, y, width, height)):
                    raise ValueError("Coordinates must be finite")
            except (ValueError, KeyError) as error:
                issues.append(("Invalid YOLO row", f"Row {row} · {line.strip()} · {error}"))
                continue

            if not all(0 <= value <= 1 for value in (x, y, width, height)):
                issues.append(("YOLO value outside 0–1", f"Row {row} · {line.strip()}"))
            xmin, ymin = (x - width / 2) * image_width, (y - height / 2) * image_height
            xmax, ymax = (x + width / 2) * image_width, (y + height / 2) * image_height
            boxes.append((class_name, row, xmin, ymin, xmax, ymax))
    return boxes, issues


def read_boxes(images, label_folder, class_names=None):
    """Read VOC XML, or YOLO TXT when a numeric class dictionary is supplied."""
    suffix = ".xml" if class_names is None else ".txt"
    labels = {path.stem: path for path in sorted(label_folder.glob(f"*{suffix}")) if path.is_file()}
    image_stems = [path.stem for path in images["path"]]
    unmatched = labels.keys() - set(image_stems)
    boxes = []
    issues = [("—", labels[stem].name, "Label file without image", "") for stem in sorted(unmatched)]

    for image in images.itertuples(index=False):
        label_path = labels.get(image.path.stem)
        if label_path is None:
            issues.append((image.split, image.file, "Label file missing", ""))
            continue

        try:
            if class_names is None:
                image_boxes, image_issues = _read_voc(label_path, image)
            else:
                image_boxes, image_issues = _read_yolo(label_path, image, class_names)
        except (OSError, ValueError, ElementTree.ParseError) as error:
            issues.append((image.split, label_path.name, "Label file unreadable", str(error)))
            continue

        issues.extend((image.split, label_path.name, check, detail) for check, detail in image_issues)
        if not image_boxes:
            issues.append((image.split, label_path.name, "Label file without boxes", ""))

        for class_name, row, xmin, ymin, xmax, ymax in image_boxes:
            detail = f"Box {row} · {class_name} · {(xmin, ymin, xmax, ymax)}"
            if xmax <= xmin or ymax <= ymin:
                issues.append((image.split, label_path.name, "Box width or height not positive", detail))
            if pd.notna(image.width):
                tol_x, tol_y = image.width * 1e-5, image.height * 1e-5
                if xmin < -tol_x or ymin < -tol_y or xmax > image.width + tol_x or ymax > image.height + tol_y:
                    issues.append((image.split, label_path.name, "Box outside the image", detail))
            boxes.append((image.path, image.file, image.split, class_name, row, xmin, ymin, xmax, ymax))

    table = pd.DataFrame(boxes, columns=BOX_COLUMNS)
    located = table.dropna(subset=BOX_COORDS)
    duplicates = located[located.duplicated(["path", "class", *BOX_COORDS])]
    issues.extend((row.split, row.file, "Duplicate box", f"Row {row.row}") for row in duplicates.itertuples())
    return table, issues


def show_issues(issues, limit=25):
    table = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    if table.empty:
        print("No file was flagged by these checks.")
    else:
        display(table["Check"].value_counts().rename("Records").to_frame())
        display(table.head(limit))
    return table


def class_distribution(images, boxes, classes=None):
    table = boxes.groupby("class").agg(Boxes=("path", "size"), Images=("path", "nunique"))
    if classes is not None:
        table = table.reindex(list(classes), fill_value=0)
    table["Image share (%)"] = (100 * table["Images"] / max(len(images), 1)).round(2)
    split_counts = pd.crosstab(boxes["class"], boxes["split"])
    if len(images["split"].unique()) > 1:
        for split in images["split"].unique():
            counts = split_counts.get(split, pd.Series(dtype=int))
            table[f"{split} boxes"] = counts.reindex(table.index, fill_value=0)
    return table.sort_values("Boxes", ascending=False).rename_axis("Class")


def plot_distribution(table):
    order = table.iloc[::-1]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, max(3.4, len(table) * 0.34)))
    for ax, column, color in zip(axes, ("Boxes", "Images"), ("#147D78", "#355C8C")):
        bars = ax.barh(order.index, order[column], color=color)
        ax.bar_label(bars, padding=4, fontsize=8)
        ax.set_xlabel(f"{column}")
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        ax.margins(x=0.19)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    plt.show()


def box_scales(images, boxes, image_size=640, small_side=16):
    """Measure box size after scaling the full image with its aspect ratio intact."""
    sizes = images.set_index("path")[["width", "height"]].max(axis=1)
    longest_side = boxes["path"].map(sizes)
    width = boxes["xmax"] - boxes["xmin"]
    height = boxes["ymax"] - boxes["ymin"]
    valid = longest_side.gt(0) & width.gt(0) & height.gt(0)
    short_side = pd.concat([width, height], axis=1).min(axis=1)
    table = boxes.loc[valid, ["class"]].copy()
    table["pixels"] = short_side[valid] * image_size / longest_side[valid]
    table["small"] = table["pixels"] < small_side
    result = table.groupby("class").agg(
        Boxes=("pixels", "size"),
        Median=("pixels", "median"),
        Small=("small", "sum"),
    )
    result["Small box share (%)"] = (100 * result["Small"] / result["Boxes"]).round(1)
    return result.rename(columns={"Median": "Median short side (px)", "Small": f"Short side < {small_side} px"}).round(2)


def plot_gallery(images, boxes, examples, classes=()):
    """Draw example boxes in pixel coordinates on a resized display image."""
    if not examples:
        print("No example to show.")
        return
    chosen = images[images["file"].isin(examples)]
    selected_boxes = boxes[boxes["path"].isin(chosen["path"]) & boxes["class"].isin(classes)]
    present = sorted(selected_boxes["class"].unique())
    palette = dict(zip(present, cycle(plt.get_cmap("tab10").colors)))
    rows = (len(examples) + 1) // 2
    fig, axes = plt.subplots(rows, 2, squeeze=False, figsize=(12, 4.25 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (filename, caption) in zip(axes.flat, examples.items()):
        candidates = chosen[chosen["file"] == filename]
        if candidates.empty:
            ax.set_title(f"{filename} · file not found", fontsize=9)
            continue
        entry = candidates.iloc[0]
        try:
            with Image.open(entry["path"]) as image:
                width, height = image.size
                image.draft("RGB", (1000, 1000))
                picture = image.convert("RGB")
                picture.thumbnail((1000, 760))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            ax.set_title(f"{filename} · {error}", fontsize=8)
            continue

        ax.imshow(picture)
        scale_x, scale_y = picture.width / width, picture.height / height
        for class_name, xmin, ymin, xmax, ymax in selected_boxes.loc[
            selected_boxes["path"] == entry["path"], ["class", *BOX_COORDS]
        ].itertuples(index=False, name=None):
            ax.add_patch(Rectangle(
                (xmin * scale_x, ymin * scale_y), (xmax - xmin) * scale_x, (ymax - ymin) * scale_y,
                fill=False, edgecolor=palette[class_name], linewidth=1.8,
            ))
        ax.set_xlim(0, picture.width)
        ax.set_ylim(picture.height, 0)
        ax.set_title(f"{caption}\n{filename} · {entry['split']}", fontsize=9)

    handles = [Patch(facecolor="none", edgecolor=color, label=name) for name, color in palette.items()]
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False)
    fig.tight_layout(rect=(0, 0.09 if handles else 0, 1, 1))
    plt.show()
