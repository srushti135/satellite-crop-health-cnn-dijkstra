"""Dataset loading, EuroSAT RGB download/splitting, and sample satellite asset creation."""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from config import (
    BATCH_SIZE,
    DEV_MAX_SAMPLES_PER_CLASS,
    EUROSAT_CLASSES,
    EUROSAT_HF_DATASET_ID,
    EUROSAT_LOCAL_DIR,
    IMAGE_SIZE,
    RANDOM_SEED,
    SAMPLE_DATA_DIR,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
    configure_logging,
)

logger = configure_logging()


def download_eurosat_dataset(
    output_dir: Path = EUROSAT_LOCAL_DIR,
    max_per_class: Optional[int] = None,
    dataset_id: str = EUROSAT_HF_DATASET_ID,
) -> Path:
    """Download the genuine EuroSAT RGB dataset from Hugging Face into class subfolders.

    Args:
        output_dir: Destination root where <ClassName>/<idx>.png files are saved.
        max_per_class: Optional cap per class (useful for CPU development mode).
        dataset_id: Hugging Face dataset repository ID.

    Returns:
        Path to the populated local EuroSAT directory.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required to download EuroSAT from Hugging Face. "
            "Install it via 'pip install datasets huggingface-hub'."
        ) from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Hugging Face dataset '%s'...", dataset_id)
    ds_dict = load_dataset(dataset_id)

    # Combine available splits (usually 'train') and save under class folders
    # so we can perform our own deterministic stratified train/val/test split.
    class_counts: Dict[str, int] = {}
    label_names: Optional[List[str]] = None

    for split_name, split_ds in ds_dict.items():
        logger.info("Processing HF split '%s' (%d samples)...", split_name, len(split_ds))
        if label_names is None and "label" in split_ds.features:
            feature = split_ds.features["label"]
            if hasattr(feature, "names"):
                label_names = list(feature.names)

        for idx, record in enumerate(split_ds):
            raw_label = record.get("label")
            if isinstance(raw_label, int) and label_names is not None:
                class_name = label_names[raw_label]
            else:
                class_name = str(raw_label)

            current_count = class_counts.get(class_name, 0)
            if max_per_class is not None and current_count >= max_per_class:
                if label_names and all(
                    class_counts.get(c, 0) >= max_per_class for c in label_names
                ):
                    break
                continue

            class_dir = output_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            img = record.get("image")
            if img is None:
                continue

            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.asarray(img))
            img = img.convert("RGB")
            img_path = class_dir / f"{class_name}_{current_count:05d}.jpg"
            img.save(img_path, format="JPEG", quality=95)
            class_counts[class_name] = current_count + 1

            if (idx + 1) % 2000 == 0:
                logger.info("Saved %d images so far...", sum(class_counts.values()))

    logger.info("EuroSAT RGB saved to %s. Class counts: %s", output_dir, class_counts)
    return output_dir


def inspect_dataset(dataset_dir: Path = EUROSAT_LOCAL_DIR) -> Dict[str, Any]:
    """Inspect a local EuroSAT directory and return class counts and image metadata."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        return {
            "exists": False,
            "path": str(dataset_dir),
            "total_images": 0,
            "class_counts": {},
            "sample_dimensions": None,
        }

    valid_exts = {".jpg", ".jpeg", ".png"}
    class_counts: Dict[str, int] = {}
    sample_dims: Optional[Tuple[int, int, int]] = None

    for class_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        files = [
            f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in valid_exts
        ]
        if not files:
            continue
        class_counts[class_dir.name] = len(files)
        if sample_dims is None:
            with Image.open(files[0]) as sample_img:
                rgb = sample_img.convert("RGB")
                sample_dims = (rgb.height, rgb.width, 3)

    return {
        "exists": len(class_counts) > 0,
        "path": str(dataset_dir),
        "num_classes": len(class_counts),
        "total_images": sum(class_counts.values()),
        "class_counts": class_counts,
        "sample_dimensions": sample_dims,
    }


def _collect_image_paths_and_labels(
    dataset_dir: Path,
    dev_mode: bool = False,
    max_per_class: int = DEV_MAX_SAMPLES_PER_CLASS,
) -> Tuple[List[str], List[int], List[str]]:
    """Collect file paths and integer class labels from class subdirectories."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"EuroSAT dataset directory not found at '{dataset_dir}'. "
            "Run 'python -m src.data_loader --download' first."
        )

    valid_exts = {".jpg", ".jpeg", ".png"}
    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in '{dataset_dir}'.")

    class_names = [d.name for d in class_dirs]
    file_paths: List[str] = []
    labels: List[int] = []

    for label_idx, class_dir in enumerate(class_dirs):
        images = sorted(
            [f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in valid_exts]
        )
        if dev_mode and max_per_class > 0:
            images = images[:max_per_class]
        for img_path in images:
            file_paths.append(str(img_path))
            labels.append(label_idx)

    if not file_paths:
        raise ValueError(f"No valid images found inside '{dataset_dir}'.")

    return file_paths, labels, class_names


def create_train_val_test_datasets(
    dataset_dir: Path = EUROSAT_LOCAL_DIR,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
    dev_mode: bool = False,
    max_per_class: int = DEV_MAX_SAMPLES_PER_CLASS,
    random_seed: int = RANDOM_SEED,
) -> Tuple[Any, Any, Any, List[str], Dict[str, int]]:
    """Create memory-efficient tf.data.Dataset splits (train / val / independent test).

    Returns:
        train_ds, val_ds, test_ds, class_names, split_sizes
    """
    import tensorflow as tf

    file_paths, labels, class_names = _collect_image_paths_and_labels(
        dataset_dir=dataset_dir,
        dev_mode=dev_mode,
        max_per_class=max_per_class,
    )

    # Stratified split: Train vs (Val + Test)
    val_test_ratio = VAL_SPLIT + TEST_SPLIT
    x_train, x_temp, y_train, y_temp = train_test_split(
        file_paths,
        labels,
        test_size=val_test_ratio,
        stratify=labels,
        random_state=random_seed,
    )

    # Split remaining evenly (or proportionally) into Validation and Independent Test
    test_portion_of_temp = TEST_SPLIT / val_test_ratio
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=test_portion_of_temp,
        stratify=y_temp,
        random_state=random_seed,
    )

    def _load_and_preprocess(path_tensor: tf.Tensor, label_tensor: tf.Tensor):
        raw = tf.io.read_file(path_tensor)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, [image_size[1], image_size[0]])
        img = tf.cast(img, tf.float32) / 255.0
        return img, label_tensor

    autotune = tf.data.AUTOTUNE

    def _build_ds(paths: List[str], ys: List[int], shuffle: bool) -> tf.data.Dataset:
        ds = tf.data.Dataset.from_tensor_slices((paths, ys))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(paths), seed=random_seed, reshuffle_each_iteration=True)
        ds = ds.map(_load_and_preprocess, num_parallel_calls=autotune)
        ds = ds.batch(batch_size).prefetch(autotune)
        return ds

    train_ds = _build_ds(x_train, y_train, shuffle=True)
    val_ds = _build_ds(x_val, y_val, shuffle=False)
    test_ds = _build_ds(x_test, y_test, shuffle=False)

    split_sizes = {
        "train": len(x_train),
        "val": len(x_val),
        "test": len(x_test),
        "total": len(file_paths),
        "train_ratio": TRAIN_SPLIT,
        "val_ratio": VAL_SPLIT,
        "test_ratio": TEST_SPLIT,
    }
    logger.info(
        "Created stratified datasets -> Train: %d, Val: %d, Test: %d (%d classes)",
        split_sizes["train"],
        split_sizes["val"],
        split_sizes["test"],
        len(class_names),
    )
    return train_ds, val_ds, test_ds, class_names, split_sizes


def generate_sample_multispectral_geotiff(
    output_path: Optional[Path] = None,
    height: int = 120,
    width: int = 120,
) -> Path:
    """Create a clearly labeled synthetic 4-band Sentinel-2-like GeoTIFF for NDVI demo.

    Band layout (reflectance scaled 0-10000 like Sentinel-2 L2A):
        Band 1: Blue
        Band 2: Green
        Band 3: Red
        Band 4: Near-Infrared (NIR)
    """
    import rasterio
    from rasterio.transform import from_origin

    if output_path is None:
        output_path = SAMPLE_DATA_DIR / "sample_sentinel2_field_demo.tif"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)

    # Base healthy crop reflectance (low Red, high NIR -> NDVI ~ 0.65)
    blue = rng.normal(450, 35, (height, width))
    green = rng.normal(750, 45, (height, width))
    red = rng.normal(500, 40, (height, width))
    nir = rng.normal(2800, 120, (height, width))

    # Add a stressed vegetation zone in the top-left / center-left (higher Red, lower NIR)
    red[10:55, 10:55] = rng.normal(1450, 80, (45, 45))
    nir[10:55, 10:55] = rng.normal(1750, 90, (45, 45))

    # Add a moderate vegetation transition belt
    red[55:80, 10:70] = rng.normal(950, 60, (25, 60))
    nir[55:80, 10:70] = rng.normal(2150, 100, (25, 60))

    # Add a dense healthy orchard/crop patch in bottom-right (NDVI ~ 0.72)
    red[65:110, 70:112] = rng.normal(420, 30, (45, 42))
    nir[65:110, 70:112] = rng.normal(3200, 130, (45, 42))

    # Add a narrow irrigation canal / road barrier (nodata = -9999)
    nodata_val = -9999.0
    for band in (blue, green, red, nir):
        band[35:45, 58:64] = nodata_val
        band[45:90, 58:62] = nodata_val

    stack = np.stack([blue, green, red, nir], axis=0).astype(np.float32)
    # Clip valid reflectance pixels to positive values
    valid = stack != nodata_val
    stack[valid] = np.clip(stack[valid], 10.0, 10000.0)

    transform = from_origin(77.5900, 12.9750, 0.0001, 0.0001)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=4,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=nodata_val,
    ) as dst:
        dst.write(stack)
        dst.set_band_description(1, "Blue (B2)")
        dst.set_band_description(2, "Green (B3)")
        dst.set_band_description(3, "Red (B4)")
        dst.set_band_description(4, "NIR (B8)")

    logger.info("Generated demonstration 4-band GeoTIFF at %s", output_path)
    return output_path


def generate_sample_rgb_image(output_path: Optional[Path] = None) -> Path:
    """Create a small sample RGB satellite-style patch for quick UI upload testing."""
    if output_path is None:
        output_path = SAMPLE_DATA_DIR / "sample_agricultural_patch_rgb.png"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    # Patchwork agricultural parcel colors (greens and earthy browns)
    img[:, :] = [55, 115, 48]
    img[10:60, 10:65] = [132, 118, 72]  # Dry/harvested field parcel
    img[65:118, 65:120] = [38, 98, 42]  # Dense green parcel
    img[58:64, :] = [165, 155, 138]  # Rural access road
    noise = rng.integers(-12, 13, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    Image.fromarray(img, mode="RGB").save(output_path)
    return output_path


def ensure_sample_assets() -> Dict[str, Path]:
    """Ensure sample RGB and demonstration multispectral GeoTIFF assets exist."""
    rgb_path = SAMPLE_DATA_DIR / "sample_agricultural_patch_rgb.png"
    tif_path = SAMPLE_DATA_DIR / "sample_sentinel2_field_demo.tif"

    if not rgb_path.exists():
        generate_sample_rgb_image(rgb_path)
    if not tif_path.exists():
        try:
            generate_sample_multispectral_geotiff(tif_path)
        except Exception as exc:
            logger.warning("Could not create sample GeoTIFF: %s", exc)

    return {"sample_rgb": rgb_path, "sample_geotiff": tif_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="EuroSAT RGB dataset downloader and inspector.")
    parser.add_argument("--download", action="store_true", help="Download giswqs/EuroSAT_RGB from Hugging Face.")
    parser.add_argument("--dev", action="store_true", help="Download a small subset per class for quick testing.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Override max images per class.")
    parser.add_argument("--inspect", action="store_true", help="Inspect local EuroSAT directory.")
    parser.add_argument("--create-samples", action="store_true", help="Create sample RGB and GeoTIFF files.")
    args = parser.parse_args()

    if args.create_samples:
        paths = ensure_sample_assets()
        print("Sample assets ready:", paths)

    if args.download:
        cap = args.max_per_class if args.max_per_class is not None else (
            DEV_MAX_SAMPLES_PER_CLASS if args.dev else None
        )
        download_eurosat_dataset(max_per_class=cap)

    if args.inspect or not (args.download or args.create_samples):
        info = inspect_dataset()
        print("Dataset inspection:", info)
        print("Expected EuroSAT classes:", EUROSAT_CLASSES)


if __name__ == "__main__":
    main()
