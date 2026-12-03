
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from PIL import Image


# ---------------- CONFIGURATION ----------------

DATA_DIR = Path("data/buildings/spacenet2_paris")

IMAGE_DIR = DATA_DIR / "images"
ANNOTATION_DIR = DATA_DIR / "annotations"

OUTPUT_DIR = DATA_DIR / "processed"

MASK_DIR = OUTPUT_DIR / "masks"

# GeoJSON uses EPSG:4326 by default unless it declares another CRS.
DEFAULT_GEOJSON_CRS = "EPSG:4326"


# ---------------- FILE MATCHING ----------------

def get_image_id(path):
    return path.stem.replace("_PS-RGB", "")


def get_annotation_id(path):
    return path.stem.replace("_geojson_buildings", "")


# ---------------- LOAD GEOJSON ----------------

def load_geometries(geojson_path, target_crs):

    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Read declared CRS when available.
    source_crs = DEFAULT_GEOJSON_CRS

    crs_info = data.get("crs")

    if crs_info:
        source_crs = crs_info.get(
            "properties", {}
        ).get("name", DEFAULT_GEOJSON_CRS)

    geometries = []

    for feature in data.get("features", []):

        geometry = feature.get("geometry")

        if not geometry:
            continue

        geometry_type = geometry.get("type")

        if geometry_type not in ("Polygon", "MultiPolygon"):
            continue

        # Reproject GeoJSON geometry into image CRS.
        projected_geometry = transform_geom(
            source_crs,
            target_crs,
            geometry
        )

        geometries.append(projected_geometry)

    return geometries


# ---------------- GENERATE MASK ----------------

def generate_mask(image_path, annotation_path):

    with rasterio.open(image_path) as src:

        width = src.width
        height = src.height

        transform = src.transform
        image_crs = src.crs

        if image_crs is None:
            raise ValueError(
                f"Image has no CRS: {image_path.name}"
            )

        geometries = load_geometries(
            annotation_path,
            image_crs
        )

        if geometries:

            mask = rasterize(
                [(geometry, 1) for geometry in geometries],
                out_shape=(height, width),
                transform=transform,
                fill=0,
                dtype=np.uint8,
                all_touched=False
            )

        else:
            mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

    return mask, len(geometries)


# ---------------- MAIN PREPROCESSING ----------------

def main():

    MASK_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(IMAGE_DIR.glob("*.tif"))
    annotations = list(ANNOTATION_DIR.glob("*.geojson"))

    annotation_map = {
        get_annotation_id(path): path
        for path in annotations
    }

    print(f"Images found: {len(images)}")
    print(f"Annotations found: {len(annotations)}")

    processed = 0
    skipped = 0
    total_buildings = 0

    for index, image_path in enumerate(images, start=1):

        image_id = get_image_id(image_path)

        annotation_path = annotation_map.get(image_id)

        if annotation_path is None:

            print(f"Skipping unmatched image: {image_id}")
            skipped += 1
            continue

        try:

            mask, building_count = generate_mask(
                image_path,
                annotation_path
            )

            output_path = MASK_DIR / f"{image_id}.png"

            Image.fromarray(mask * 255).save(output_path)

            total_buildings += building_count
            processed += 1

            if index % 50 == 0:
                print(
                    f"Processed {index}/{len(images)} images"
                )

        except Exception as e:

            print(f"ERROR: {image_id}: {e}")
            skipped += 1

    print("\n========== PREPROCESSING COMPLETE ==========")

    print(f"Successfully processed: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Building geometries: {total_buildings}")

    print(f"Masks saved in: {MASK_DIR}")

    print("=============================================")


if __name__ == "__main__":
    main()
