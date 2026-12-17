"""Tests for add_image_ids.py.

Run inside the combine_stacks conda env (CI does not run Python tests):
    pytest tests/test_add_image_ids.py
"""

import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

BIN = Path(__file__).parent.parent / "modules/models/resources/usr/bin"
OME_NS = "http://www.openmicroscopy.org/Schemas/OME/2016-06"
PLANE_SHAPE = (2, 8, 8)


def write_dataset(directory, image_name, n_channels=2):
    """
    A Leica/Viventis-style multi-file OME-TIFF: one binary-only TIFF per
    channel, and a companion with the fixed name those exports use.
    """
    directory.mkdir(parents=True)
    companion_name = "ome-tiff.companion.ome"
    companion_uuid = f"urn:uuid:{uuid.uuid4()}"
    members, tiff_data, channels = [], [], []
    for c in range(n_channels):
        member = directory / f"t0001_Ch{c + 1}.tif"
        member_uuid = f"urn:uuid:{uuid.uuid4()}"
        tifffile.imwrite(
            member,
            np.zeros(PLANE_SHAPE, dtype=np.uint16),
            description=(
                f'<OME xmlns="{OME_NS}" UUID="{member_uuid}">'
                f'<BinaryOnly MetadataFile="{companion_name}" UUID="{companion_uuid}" />'
                "</OME>"
            ),
            metadata=None,
            photometric="minisblack",
        )
        members.append(member)
        channels.append(f'<Channel ID="Channel:0:{c}" SamplesPerPixel="1" />')
        tiff_data.append(
            f'<TiffData FirstC="{c}" FirstZ="0" FirstT="0" IFD="0" '
            f'PlaneCount="{PLANE_SHAPE[0]}">'
            f'<UUID FileName="{member.name}">{member_uuid}</UUID></TiffData>'
        )
    companion = directory / companion_name
    companion.write_text(
        f'<OME xmlns="{OME_NS}" UUID="{companion_uuid}">'
        f'<Image ID="Image:0" Name="{image_name}">'
        f'<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" '
        f'SizeX="{PLANE_SHAPE[2]}" SizeY="{PLANE_SHAPE[1]}" SizeZ="{PLANE_SHAPE[0]}" '
        f'SizeC="{n_channels}" SizeT="1">'
        + "".join(channels)
        + "".join(tiff_data)
        + "</Pixels></Image></OME>"
    )
    return members, companion


def write_csv(path, img_paths, **columns):
    n = len(img_paths)
    df = pd.DataFrame(
        {
            "img_path": [str(p) for p in img_paths],
            "num_slices": [PLANE_SHAPE[0]] * n,
            "height": [PLANE_SHAPE[1]] * n,
            "width": [PLANE_SHAPE[2]] * n,
            "channels": [2] * n,
            **columns,
        }
    )
    df.to_csv(path, index=False)
    return path


def run_script(name, *args, cwd):
    return subprocess.run(
        [sys.executable, str(BIN / name), *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def add_image_ids(tmp_path, img_paths):
    in_csv = write_csv(tmp_path / "images.csv", img_paths)
    out_csv = tmp_path / "with_ids.csv"
    result = run_script(
        "add_image_ids.py", "--img-csv", in_csv, "--output-csv", out_csv, cwd=tmp_path
    )
    return result, out_csv


def test_datasets_with_the_same_companion_name_get_distinct_ids(tmp_path):
    _, first = write_dataset(tmp_path / "pos1", "Position 1")
    _, second = write_dataset(tmp_path / "pos2", "Position 2")
    loose = tmp_path / "loose.tif"
    tifffile.imwrite(loose, np.zeros(PLANE_SHAPE, dtype=np.uint8))

    result, out_csv = add_image_ids(tmp_path, [first, second, loose])

    assert result.returncode == 0, result.stderr
    df = pd.read_csv(out_csv, keep_default_na=False)
    assert list(df["image_id"]) == [
        "Position 1_companion_ome",
        "Position 2_companion_ome",
        "loose_tif",
    ]
    # Every CSV shares these columns, so preprocessed and source rows can be merged
    assert list(df["prep_hash"]) == ["", "", ""]


def test_member_listed_with_its_companion_is_rejected(tmp_path):
    members, companion = write_dataset(tmp_path / "pos1", "Position 1")

    result, out_csv = add_image_ids(tmp_path, [companion, members[1]])

    assert result.returncode != 0
    assert f"{members[1]}: a file of a multi-file dataset" in result.stderr
    assert "Entry points to list instead" not in result.stderr
    assert not out_csv.exists()


def test_member_without_its_companion_names_the_companion(tmp_path):
    members, companion = write_dataset(tmp_path / "pos1", "Position 1")

    result, _ = add_image_ids(tmp_path, members)

    assert result.returncode != 0
    for member in members:
        assert f"{member}: a file of a multi-file dataset" in result.stderr
    assert f"Entry points to list instead: ['{companion}']" in result.stderr


def test_non_image_rows_are_rejected_with_their_reason(tmp_path):
    notes = tmp_path / "notes.json"
    notes.write_text("{}")

    result, _ = add_image_ids(tmp_path, [notes, tmp_path / "missing.tif"])

    assert result.returncode != 0
    assert f"{notes}: no reader for this file type" in result.stderr
    assert f"{tmp_path / 'missing.tif'}: not found" in result.stderr
