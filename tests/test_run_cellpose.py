"""Checks run_cellpose.set_axes against Cellpose 3's own image conversion.

Run in the Cellpose environment; elsewhere the tests skip.
"""

import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

BIN_DIR = Path(__file__).resolve().parents[1] / "modules/models/resources/usr/bin"
sys.path.insert(0, str(BIN_DIR))

pytest.importorskip("cellpose", reason="Cellpose environment not active")
from cellpose import transforms  # noqa: E402

if int(version("cellpose").split(".")[0]) != 3:
    pytest.skip("run_cellpose.py targets Cellpose 3", allow_module_level=True)

import run_cellpose  # noqa: E402


def marked_czyx(c: int, z: int) -> np.ndarray:
    """CZYX image whose every pixel records its own channel and plane"""
    img = np.zeros((c, z, 4, 5), dtype=np.float32)
    for ci in range(c):
        for zi in range(z):
            img[ci, zi] = 10 * zi + ci
    return img


@pytest.mark.parametrize("c", [1, 2])
@pytest.mark.parametrize("z", [1, 3])
@pytest.mark.parametrize("do_3D", [True, False])
@pytest.mark.parametrize("stitch", [0.0, 0.5])
def test_set_axes_gives_cellpose_the_right_planes(c, z, do_3D, stitch):
    img = marked_czyx(c, z)
    config = {"do_3D": do_3D, "stitch_threshold": stitch}
    if z == 1 and stitch > 0:
        with pytest.warns(UserWarning, match="stitch_threshold"):
            run_cellpose.set_axes(img, config)
    else:
        run_cellpose.set_axes(img, config)

    # The same call CellposeModel.eval makes; channels=None keeps them all
    out = transforms.convert_image(
        img,
        None,
        channel_axis=config["channel_axis"],
        z_axis=config["z_axis"],
        do_3D=config["do_3D"] or config["stitch_threshold"] > 0,
    )

    if z == 1:
        assert config["do_3D"] is False
        assert config["stitch_threshold"] == 0.0
        assert out.shape[:2] == (4, 5)
        assert [out[0, 0, ci] for ci in range(c)] == list(range(c))
    else:
        assert config["do_3D"] is do_3D
        assert config["stitch_threshold"] == stitch
        assert out.shape[:3] == (z, 4, 5)
        for zi in range(z):
            assert [out[zi, 0, 0, ci] for ci in range(c)] == [
                10 * zi + ci for ci in range(c)
            ]
