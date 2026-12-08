"""Tests for the streamed postprocessing in combine_stacks.py.

ConnectedComponents is checked against scipy.ndimage.label on the whole
volume (numbering included) and against dask_image, which master used, on
volumes split into several dask chunks (partition only: dask_image numbers by
chunk). SAMLinker is checked for labels that pass the uint8 and uint16
ranges, which master's connect_sam wrapped.

Run inside an env with the combine_stacks dependencies plus dask_image:
    pytest tests/test_combine_stacks_postprocess.py
"""

import importlib.util
from pathlib import Path

import dask.array as da
import dask_image.ndmeasure
import numpy as np
import pytest
import scipy.ndimage as ndi
from aiod_utils.io import check_dtype

TESTS_DIR = Path(__file__).parent
SCRIPT = TESTS_DIR.parent / "modules/models/resources/usr/bin/combine_stacks.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cs = load("combine_stacks", SCRIPT)


def planes_of(vol):
    """make_planes for a volume: a fresh iterator of uint16 planes per call."""
    return lambda: iter(vol.astype(np.uint16))


def same_partition(a, b):
    """True if a and b group the same voxels, whatever the label numbers."""
    if not np.array_equal(a > 0, b > 0):
        return False
    fg = a > 0
    pairs = np.unique(np.stack([a[fg].astype(np.int64), b[fg].astype(np.int64)]), axis=1)
    return pairs.shape[1] == len(np.unique(a[fg])) == len(np.unique(b[fg]))


def blobs(shape, seed, threshold=0.55, labels=False):
    """Smooth random foreground; with labels, random instance ids on it."""
    rng = np.random.default_rng(seed)
    fg = ndi.gaussian_filter(rng.random(shape), 1.5) > threshold
    if not labels:
        return fg.astype(np.uint16)
    return (fg * rng.integers(1, 12, size=shape)).astype(np.uint16)


# ---------------------------------------------------------------- connected components

CC_VOLUMES = {
    "blobs": lambda: blobs((12, 40, 50), 0),
    "blobs-instance-input": lambda: blobs((10, 30, 30), 1, labels=True),
    "dense": lambda: blobs((8, 30, 30), 2, threshold=0.4),
    "sparse": lambda: blobs((8, 30, 30), 3, threshold=0.62),
    "single-slice": lambda: blobs((1, 40, 40), 4),
    "empty": lambda: np.zeros((5, 10, 10), np.uint16),
    "full": lambda: np.ones((4, 6, 7), np.uint16),
    "z-gap": lambda: np.pad(np.ones((3, 4, 4), np.uint16), ((0, 0), (1, 1), (1, 1)))
    * np.array([1, 0, 1])[:, None, None],
}


@pytest.mark.parametrize("name", list(CC_VOLUMES))
def test_cc_matches_scipy_numbering(name):
    vol = CC_VOLUMES[name]()
    expected, n = ndi.label(vol != 0)
    cc = cs.ConnectedComponents(planes_of(vol))
    out = np.stack(list(cc.planes()))
    assert cc.n == n
    assert out.dtype == check_dtype(None, max_val=n)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("chunks", [(4, 20, 25), (3, 13, 17), (1, 40, 50)])
@pytest.mark.parametrize("seed", [0, 1])
def test_cc_matches_dask_image_partition_across_chunks(chunks, seed):
    # Above one dask chunk master's numbering follows the chunks; the
    # partition must still match
    vol = blobs((12, 40, 50), seed)
    labelled, n = dask_image.ndmeasure.label(da.from_array(vol, chunks=chunks))
    labelled = labelled.compute()
    out = np.stack(list(cs.ConnectedComponents(planes_of(vol)).planes()))
    assert out.max() == int(n)
    assert same_partition(out, labelled)


# ---------------------------------------------------------------- SAM linking


def run_linker(vol, threshold):
    linker = cs.SAMLinker(planes_of(vol), iou_threshold=threshold)
    return np.stack(list(linker.planes())), linker


def wrapping_volume(dtype, D=16, K=20):
    """K objects per slice, never linked (IoU 0.25), so labels climb by K per slice."""
    vol = np.zeros((D, 64, 128), dtype)
    for z in range(D):
        for k in range(K):
            y, x = (k // 10) * 20 + 2, (k % 10) * 12 + 2
            s = 8 if z % 2 == 0 else 4
            vol[z, y : y + s, x : x + s] = k + 1
    return vol


def test_sam_does_not_wrap_in_uint8():
    # Master wrapped labels past 255 on a uint8 volume and deleted foreground
    vol8 = wrapping_volume(np.uint8)
    out, linker = run_linker(vol8, 0.8)
    assert linker.n == 16 * 20
    assert len(np.unique(out)) - 1 == 16 * 20
    assert not ((vol8 > 0) & (out == 0)).any()


def test_sam_does_not_wrap_past_uint16():
    # Master also wraps at 65535 in uint16 (mapping_arr); the linker does not
    # One-pixel labels on alternating columns: boxes touch, pixels never
    # overlap, so every slice adds 160 * 160 new labels (76,800 in all)
    vol = np.zeros((3, 160, 320), np.uint16)
    ids = np.arange(1, 160 * 160 + 1, dtype=np.uint16).reshape(160, 160)
    vol[0, :, 0::2] = ids
    vol[1, :, 1::2] = ids
    vol[2, :, 0::2] = ids
    out, linker = run_linker(vol, 0.8)
    assert linker.n == 3 * 160 * 160
    assert out.dtype == np.uint32
    assert not ((vol > 0) & (out == 0)).any()


@pytest.mark.parametrize("dtype, max_val", [(np.uint32, None), (None, 70000)])
def test_tiff_refuses_more_than_65535_labels(tmp_path, dtype, max_val):
    # ImageJ TIFFs cannot hold uint32: fail with a clear message, before writing
    planes = [np.full((4, 4), 70000, dtype=np.uint32)]
    path = tmp_path / "out.tif"
    with pytest.raises(ValueError, match="more than 65,535 labels"):
        cs.write_tiff(lambda: iter(planes), (4, 4), str(path), binary=False,
                      metadata={}, dtype=dtype, max_val=max_val)
    assert not path.exists()
