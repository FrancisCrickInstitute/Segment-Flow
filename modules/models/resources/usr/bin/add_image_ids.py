"""
Adds a stable image_id and prep_hash column to every row of
the input image CSV, before any preprocessing branching happens.

image_id derived from aiod_utils' bioio-based extension recognition
Necessary as we can't do this in Nextflow/Groovy!

image_id is a function of the single path (extension folded in), so this
matches whatever napari predicted regardless of which images ended up in the
run. validate_image_ids() only errors on ids nothing can disambiguate.

Each row must be one image: a multi-file dataset is given once, by its entry
point (see aiod_utils.io.group_images), never by its other files.

Preprocessed branches later overwrite prep_hash with its real value (see
preprocess_image.py)
Non-preprocessed rows keep placeholder so every row shares the same CSV cols
"""

import argparse
from pathlib import Path

from aiod_utils.io import group_images, validate_image_ids
from utils import read_img_csv


def check_one_image_per_row(img_paths):
    """
    Error on rows that are not an image of their own: files skipped as
    non-images, and files of a multi-file dataset other than its entry point.
    """
    paths = [Path(p) for p in img_paths]
    groups = group_images(paths)
    entry_points = {p.resolve() for p in groups.images}
    problems = [f"  {p}: {reason}" for p, reason in groups.skipped.items()]
    members = [
        p for p in paths if p not in groups.skipped and p.resolve() not in entry_points
    ]
    if members:
        problems += [f"  {p}: a file of a multi-file dataset" for p in members]
        listed = {p.resolve() for p in paths}
        if missing := [str(p) for p in groups.images if p.resolve() not in listed]:
            problems.append(f"Entry points to list instead: {missing}")
    if problems:
        raise ValueError(
            "Each row of the image CSV must be one image, and a multi-file "
            "dataset is given once by its entry point:\n" + "\n".join(problems)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Add a stable image_id to every row of an image CSV"
    )
    parser.add_argument("--img-csv", required=True, help="Path to the input CSV")
    parser.add_argument(
        "--output-csv", required=True, help="Path to write the augmented CSV"
    )
    args = parser.parse_args()

    df = read_img_csv(args.img_csv)
    check_one_image_per_row(df["img_path"])
    df["image_id"] = [i.value for i in validate_image_ids(df["img_path"])]
    if "prep_hash" not in df.columns:
        df["prep_hash"] = ""
    df.to_csv(Path(args.output_csv), index=False)
