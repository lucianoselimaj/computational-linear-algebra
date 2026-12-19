""" Dataset loading and leakage-free splitting for the Eigenfaces project """
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import warnings
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_olivetti_faces, fetch_lfw_people

@dataclass
class FaceDataset:
    """ Face images and metadata. X stores one flattened image per row """
    X: np.ndarray
    y: np.ndarray
    images: np.ndarray
    image_shape: tuple[int, int]
    filenames: np.ndarray
    conditions: dict[str, np.ndarray]

    @property
    def data_matrix_columns(self) -> np.ndarray:
        """ Return the data matrix with one image per column (d x N) """
        return self.X.T

@dataclass
class DatasetSplit:
    """ Train/validation/test partitions of a FaceDataset, with indices """
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray

def _resize_gray(path: Path, image_shape: tuple[int, int], intensity_range=(0.0, 1.0)):
    """ Load a grayscale image, resize to the target shape and scale intensities """
    with Image.open(path) as im:
        im = im.convert("L").resize((image_shape[1], image_shape[0]), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32)
    lo, hi = intensity_range
    arr = arr / 255.0
    return (lo + arr * (hi - lo)).astype(np.float32)

def _condition_from_name(name: str) -> dict[str, str]:
    """ Extract simple Yale condition labels from the image filename """
    s = name.lower()
    lighting = "left" if "leftlight" in s else "right" if "rightlight" in s else (
        "center" if "centerlight" in s else "unknown"
    )
    glasses = "glasses" if "glasses" in s and "noglasses" not in s else (
        "no_glasses" if "noglasses" in s else "unknown"
    )
    expressions = ("happy", "sad", "sleepy", "surprised", "wink", "normal")
    expression = next((e for e in expressions if e in s), "unknown")
    return {"lighting": lighting, "glasses": glasses, "expression": expression}

def _load_yale(local_path: Path, image_shape, intensity_range) -> FaceDataset:
    """ Load Yale face images from the local directory, resizing and normalizing them """
    extensions = {".pgm", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = sorted(p for p in local_path.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
    if not paths:
        raise FileNotFoundError(
            f"No face images found under {local_path}. Expected Yale PGM/JPG/PNG files."
        )
    records = []
    for path in paths:
        match = re.search(r"(subject\d+)", path.name.lower())
        if not match:
            # Fallback: use the first filename token as the subject identifier.
            subject = re.split(r"[._-]", path.stem)[0]
            if not subject:
                warnings.warn(f"Skipping file with no subject identifier: {path}")
                continue
        else:
            subject = match.group(1)
        try:
            image = _resize_gray(path, image_shape, intensity_range)
        except Exception as exc:
            warnings.warn(f"Skipping unreadable image {path}: {exc}")
            continue
        records.append((image, subject, str(path), _condition_from_name(path.name)))

    if not records:
        raise RuntimeError(f"No readable Yale images found in {local_path}")

    images = np.stack([r[0] for r in records])
    labels = np.asarray([r[1] for r in records])
    filenames = np.asarray([r[2] for r in records])
    condition_names = ("lighting", "glasses", "expression")
    conditions = {
        key: np.asarray([r[3][key] for r in records]) for key in condition_names
    }
    return FaceDataset(
        X=images.reshape(len(images), -1), y=labels, images=images,
        image_shape=tuple(image_shape), filenames=filenames, conditions=conditions
    )

def load_dataset(config: dict) -> FaceDataset:
    """ Load the configured dataset and preserve image/condition metadata """
    ds_cfg = config["dataset"]
    name = str(ds_cfg.get("name", "yale")).lower()
    shape = tuple(ds_cfg.get("image_shape", [64, 64]))
    intensity_range = tuple(ds_cfg.get("intensity_range", [0.0, 1.0]))

    if name == "yale":
        local_path = Path(ds_cfg.get("local_path", "data/yalefaces"))
        if not local_path.is_absolute():
            local_path = Path(__file__).resolve().parents[2] / local_path
        return _load_yale(local_path, shape, intensity_range)

    if name == "olivetti":
        bunch = fetch_olivetti_faces()
        images = np.stack([
            np.asarray(Image.fromarray((im * 255).astype(np.uint8)).resize(
                (shape[1], shape[0]), Image.Resampling.LANCZOS
            ), dtype=np.float32) / 255.0 for im in bunch.images
        ])
        return FaceDataset(images.reshape(len(images), -1), bunch.target.astype(str),
                           images, shape, np.asarray([f"olivetti_{i}" for i in range(len(images))]),
                           {"lighting": np.full(len(images), "unknown"),
                            "glasses": np.full(len(images), "unknown"),
                            "expression": np.full(len(images), "unknown")})

    if name == "lfw":
        bunch = fetch_lfw_people(color=False, resize=0.5, min_faces_per_person=5)
        images = np.stack([
            np.asarray(Image.fromarray(im).resize((shape[1], shape[0]), Image.Resampling.LANCZOS),
                       dtype=np.float32) for im in bunch.images
        ])
        images -= images.min()
        if images.max() > 0:
            images /= images.max()
        return FaceDataset(images.reshape(len(images), -1), bunch.target.astype(str),
                           images, shape, np.asarray([f"lfw_{i}" for i in range(len(images))]),
                           {"lighting": np.full(len(images), "unknown"),
                            "glasses": np.full(len(images), "unknown"),
                            "expression": np.full(len(images), "unknown")})
    raise ValueError(f"Unsupported dataset: {name}")

def split_dataset(dataset: FaceDataset, config: dict, seed: int | None = None) -> DatasetSplit:
    """ Create train/validation/test partitions. Split before fitting any transform to avoid leakage """
    split_cfg = config["split"]
    seed = int(config.get("experiment", {}).get("seed", 42) if seed is None else seed)
    n = len(dataset.y)
    indices = np.arange(n)

    if split_cfg.get("mode", "stratified") == "yale_benchmark":
        # Reserve the eleventh sorted image of each identity for testing.
        # The remaining ten are divided into training and validation.
        test_parts = []
        remaining_parts = []
        for identity in np.unique(dataset.y):
            class_idx = indices[dataset.y == identity]
            class_idx = sorted(class_idx, key=lambda i: str(dataset.filenames[i]).lower())
            if len(class_idx) < 3:
                raise ValueError(f"Identity {identity} has too few images for the Yale benchmark split.")
            test_parts.append(class_idx[-1])
            remaining_parts.extend(class_idx[:-1])
        test_idx = np.asarray(test_parts, dtype=int)
        remaining = np.asarray(remaining_parts, dtype=int)
        val_fraction = float(split_cfg.get("val_size", 0.15)) / (
            float(split_cfg.get("train_size", 0.70)) + float(split_cfg.get("val_size", 0.15))
        )
        train_idx, val_idx = train_test_split(
            remaining, test_size=val_fraction, random_state=seed,
            stratify=dataset.y[remaining] if split_cfg.get("stratify", True) else None
        )
    else:
        test_size = float(split_cfg.get("test_size", 0.15))
        val_size = float(split_cfg.get("val_size", 0.15))
        stratify = dataset.y if split_cfg.get("stratify", True) else None
        train_val_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=seed, stratify=stratify
        )
        relative_val = val_size / (1.0 - test_size)
        stratify_tv = dataset.y[train_val_idx] if split_cfg.get("stratify", True) else None
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=relative_val, random_state=seed + 1,
            stratify=stratify_tv
        )

    def take(idx):
        """ Return the images and labels corresponding to the given indices """
        return dataset.X[idx], dataset.y[idx]

    X_train, y_train = take(train_idx)
    X_val, y_val = take(val_idx)
    X_test, y_test = take(test_idx)
    return DatasetSplit(X_train, y_train, X_val, y_val, X_test, y_test,
                        np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx))