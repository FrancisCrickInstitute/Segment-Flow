import os
from collections import defaultdict
from functools import partial
from pathlib import Path

import aiod_utils.rle as aiod_rle
import numpy as np
import psutil
import scipy.ndimage as ndi
import tifffile
from aiod_utils.io import (
    check_dtype,
    extract_idxs_from_fname,
    get_combined_mask_name,
    get_mask_name,
)
from aiod_utils.preprocess import (
    get_downsample_factor,
    get_prep_hash,
    load_methods,
)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

WORKING_DTYPE = np.uint16
# offset labels wrap at this value
LABEL_MODULUS = np.iinfo(WORKING_DTYPE).max + 1


def get_preprocess_methods(config_path: str, prep_hash: str) -> list[dict]:
    """
    Find the specific preprocessing methods set matching prep_hash within the
    run's full preprocessing config (params.preprocess). Matches by
    recomputing the same hash used to create prep_hash in the first place
    (see preprocess_image.py), rather than threading the set itself through
    the pipeline's CSV, which can't safely carry raw JSON.
    """
    if not prep_hash:
        return []
    candidates = load_methods(config_path, filter_noop=True)
    for methods in candidates:
        if get_prep_hash(methods) == prep_hash:
            return methods
    raise ValueError(
        f"No preprocessing set in {config_path} matches prep_hash '{prep_hash}'"
    )


# Postprocessing streams like the combine: pass 1 walks the combined planes and
# builds small per-object tables, pass 2 walks them again (make_planes()
# rebuilds the iterator from the substack files) and applies the tables.
# Neither pass holds the volume.


def dense_dtype(single: bool, mask_type: str, max_val: int) -> np.dtype:
    """The dtype master's dense volume had before postprocessing.

    A single substack kept its decoded dtype (bool for binary, uint16 for
    instance); several were reduced to the smallest dtype fitting max_val.
    """
    if single:
        return np.dtype(bool) if mask_type == "binary" else np.dtype(np.uint16)
    return np.dtype(check_dtype(None, max_val=max_val))


class ConnectedComponents:
    """3D 6-connected components of the nonzero voxels, two passes over the planes.

    Pass 1 labels each plane's foreground in 2D (4-connected) and joins labels
    that overlap the previous plane, then resolves them with
    scipy.sparse.csgraph.connected_components. Components are numbered by
    their first voxel in z-raster order, as scipy.ndimage.label numbers them
    on the whole volume. Pass 2 (planes()) labels each plane again and maps it
    through the resulting lookup table.

    dask_image.ndmeasure.label, used before, works the same way per dask
    chunk. Its numbering matches this one while the volume fits one chunk;
    above that only the partition matches.
    """

    def __init__(self, make_planes):
        self.make_planes = make_planes
        self.offsets, edges, total, prev = [], [], 0, None
        for plane in make_planes():
            lab, n = ndi.label(plane != 0)
            ids = np.where(lab > 0, lab.astype(np.int64) + total, 0)
            if prev is not None:
                both = (prev > 0) & (ids > 0)
                if both.any():
                    # (previous id, current id) pairs, packed for np.unique
                    edges.append(np.unique((prev[both] << 32) | ids[both]))
            self.offsets.append(total)
            total += n
            prev = ids
        keys = np.concatenate(edges) if edges else np.zeros(0, dtype=np.int64)
        graph = coo_matrix(
            (np.ones(len(keys), dtype=np.int8), (keys >> 32, keys & 0xFFFFFFFF)),
            shape=(total + 1, total + 1),
        )
        _, comp = connected_components(graph, directed=False)
        # Provisional ids 1..total; number components by their lowest id
        comp = comp[1:]
        uniq, first = np.unique(comp, return_index=True)
        final = np.zeros(int(comp.max()) + 1 if comp.size else 1, dtype=np.int64)
        final[uniq[np.argsort(first)]] = np.arange(1, len(uniq) + 1)
        self.lut = np.concatenate([[0], final[comp]]).astype(np.int64)
        self.n = len(uniq)
        self.dtype = np.dtype(check_dtype(None, max_val=self.n))

    def planes(self):
        lut = self.lut.astype(self.dtype)
        for z, plane in enumerate(self.make_planes()):
            lab, _ = ndi.label(plane != 0)
            out = lut[np.where(lab > 0, lab + self.offsets[z], 0)]
            yield out


def bounding_boxes(plane: np.ndarray):
    """Labels present in the plane and their (min_row, min_col, max_row, max_col)."""
    labels, boxes = [], []
    for i, sl in enumerate(ndi.find_objects(plane), start=1):
        if sl is not None:
            labels.append(i)
            boxes.append((sl[0].start, sl[1].start, sl[0].stop, sl[1].stop))
    return np.array(labels, dtype=np.int64), np.array(boxes, dtype=np.int64).reshape(-1, 4)


class SAMLinker:
    """Link per-slice SAM labels across z, two passes over the planes.

    SAM runs on one slice at a time, so the same number means unrelated
    objects in different slices. For each pair (z, z+1), as master did:
      - candidates are label pairs whose bounding boxes touch or overlap;
      - a label of z+1 takes the z label it overlaps with IoU >= threshold
        (the highest such label if several qualify);
      - every other label of z+1 is numbered from plane z's max + 1;
      - if no bounding boxes overlap, plane z+1 keeps its raw labels.
    Finally labels are made sequential, as relabel_sequential did.

    The last two rules can give unrelated objects one label. They are kept
    to match master; changing them is model-aware postprocessing, not part of
    combining. One master bug is fixed: labels are held in int64 here, so
    they no longer wrap at the volume's dtype (uint8 whenever a
    multi-substack volume had at most 255 raw labels).

    Pass 1 stores one small mapping per plane and the labels used. Pass 2
    (planes()) applies them to the raw planes.
    """

    def __init__(self, make_planes, iou_threshold: float):
        self.make_planes = make_planes
        self.iou_threshold = iou_threshold
        self.mappings, used, prev = [], [], None
        for raw in make_planes():
            raw = raw.astype(np.int64, copy=False)
            mapping = None if prev is None else self.match(prev, raw)
            cur = raw if mapping is None else mapping[raw]
            used.append(np.unique(cur))
            self.mappings.append(mapping)
            prev = cur
        used = np.unique(np.concatenate(used)) if used else np.zeros(0, dtype=np.int64)
        self.used = used[used > 0]
        self.n = len(self.used)
        self.dtype = np.dtype(check_dtype(None, max_val=self.n))

    def match(self, curr: np.ndarray, nxt: np.ndarray):
        """Mapping from nxt's raw labels to linked labels, or None to keep them."""
        curr_labels, curr_boxes = bounding_boxes(curr)
        next_labels, next_boxes = bounding_boxes(nxt)
        b1, b2 = curr_boxes[:, None, :], next_boxes[None, :, :]
        touching = ~(
            (b1[..., 3] < b2[..., 1])
            | (b1[..., 1] > b2[..., 3])
            | (b1[..., 2] < b2[..., 0])
            | (b1[..., 0] > b2[..., 2])
        )
        # Row-major order: by current label, then next label, as master looped
        i, j = np.nonzero(touching)
        if i.size == 0:
            return None
        c, n = curr_labels[i], next_labels[j]
        # IoU from one joint histogram of the plane pair
        k = int(nxt.max()) + 1
        both = (curr > 0) & (nxt > 0)
        pair_keys, pair_counts = np.unique(curr[both] * k + nxt[both], return_counts=True)
        wanted = c * k + n
        pos = np.minimum(np.searchsorted(pair_keys, wanted), max(len(pair_keys) - 1, 0))
        found = pair_keys[pos] == wanted if len(pair_keys) else np.zeros(len(wanted), bool)
        inter = np.where(found, pair_counts[pos] if len(pair_keys) else 0, 0)
        area_c = np.bincount(curr.ravel())[c]
        area_n = np.bincount(nxt.ravel())[n]
        iou = inter / (area_c + area_n - inter)
        mapping = np.zeros(k, dtype=np.int64)
        # Later qualifying pairs overwrite earlier ones, so the highest label wins
        for cl, nl in zip(c[iou >= self.iou_threshold], n[iou >= self.iou_threshold]):
            mapping[nl] = cl
        unmatched = np.flatnonzero(mapping == 0)[1:]
        start = int(curr.max()) + 1
        mapping[unmatched] = np.arange(start, start + len(unmatched))
        return mapping

    def planes(self):
        for z, raw in enumerate(self.make_planes()):
            mapping = self.mappings[z]
            cur = raw if mapping is None else mapping[raw]
            out = np.where(cur > 0, np.searchsorted(self.used, cur) + 1, 0)
            yield out.astype(self.dtype)


class RLETile:
    """One substack's RLE, decoded a single slice at a time.

    tile[i] decodes slice i (each slice is read once, then dropped from the
    RLE). tile.labels and tile.dtype describe the decoded values, taken from
    the RLE without decoding it.
    """

    def __init__(self, rle: list):
        self.rle = rle
        self.metadata = rle[-1]
        # mask_type as recorded in the file, None if absent
        self.meta_mask_type = self.metadata.get("metadata", {}).get("mask_type")
        self.mask_type = self.meta_mask_type or aiod_rle.check_rle_type(rle)
        # Run lengths as uint32 arrays take far less memory than lists of ints
        for entry in self._entries(rle[:-1]):
            entry["counts"] = np.asarray(entry["counts"], dtype=np.uint32)

    def _entries(self, rle_slices: list):
        """Every RLE entry of the given slices: one per slice if binary, one per instance otherwise."""
        if self.mask_type == "binary":
            return rle_slices
        return [entry for rle_slice in rle_slices for entry in rle_slice]

    @classmethod
    def load(cls, path: str | Path) -> "RLETile":
        return cls(aiod_rle.load_encoding(path))

    @property
    def dtype(self):
        return np.dtype(bool) if self.mask_type == "binary" else np.dtype(np.uint16)

    @property
    def labels(self) -> np.ndarray:
        """Non-zero values present in the decoded substack."""
        if self.mask_type == "binary":
            # Odd-indexed counts are foreground runs
            has_fg = any(entry["counts"][1::2].any() for entry in self.rle[:-1])
            return np.array([1] if has_fg else [], dtype=np.int64)
        idxs = np.fromiter(
            (entry["idx"] for rle_slice in self.rle[:-1] for entry in rle_slice),
            dtype=np.int64,
        )
        return np.unique(idxs[idxs > 0])

    def __getitem__(self, i: int) -> np.ndarray:
        # aiod_rle's run-length loop is slow on numpy scalars: hand it lists
        for entry in self._entries([self.rle[i]]):
            entry["counts"] = entry["counts"].tolist()
        mask, _ = aiod_rle.decode(
            [self.rle[i], self.metadata], mask_type=self.mask_type
        )
        self.rle[i] = None
        return mask


def label_offsets(tiles: list) -> list[int]:
    """Offset for each tile's non-zero labels, for tiles sharing one z-range.

    Each tile's offset is the largest value held by the tiles before it (in
    the given order) once their own offsets are added. The addition wraps
    according to the dtype tiles are combined in.
    """
    offsets, top = [], 0
    for tile in tiles:
        offsets.append(top)
        labels = tile.labels
        if labels.size:
            top = max(top, int(((labels + top) % LABEL_MODULUS).max()))
    return offsets


def uses_label_offsets(tiles: list, image_size: tuple[int, int, int], overlap: bool):
    """Whether labels are offset: XY tiling, judged from the first tile, and no overlap."""
    _, H, W = image_size
    start_x, end_x, start_y, end_y, _, _ = tiles[0][0]
    # TODO: end_x is compared against H and end_y against W
    xy_tiling = start_x > 0 or end_x < H or start_y > 0 or end_y < W
    return xy_tiling and not overlap


def combined_max(tiles: list, image_size: tuple[int, int, int]) -> int:
    """Largest value iter_combined_slices yields with no overlap, without decoding.

    Each tile's values are its labels plus its offset (see label_offsets).
    """
    offset_labels = uses_label_offsets(tiles, image_size, overlap=False)
    starts = defaultdict(list)
    for idxs, open_fn in tiles:
        if idxs[4] < image_size[0]:
            starts[idxs[4]].append(open_fn)
    top = 0
    for open_fns in starts.values():
        opened = [open_fn() for open_fn in open_fns]
        offsets = label_offsets(opened) if offset_labels else [0] * len(opened)
        for tile, offset in zip(opened, offsets, strict=True):
            labels = tile.labels
            if labels.size:
                top = max(top, int(((labels + offset) % LABEL_MODULUS).max()))
        del opened, tile
    return top


def iter_combined_slices(tiles: list, image_size: tuple[int, int, int], overlap: bool):
    """Yield the combined (H, W) plane for each z in 0..D-1.

    tiles: one (idxs, open_fn) per substack, in CLI order. idxs is
    (start_x, end_x, start_y, end_y, start_z, end_z); open_fn() returns a tile
    where tile[i] is the substack's 2D slice i (see RLETile). Each tile is
    opened when z reaches its start_z and released after its end_z.

    With overlap, covering tiles are summed. Without, each tile is written
    into its region, with labels offset (see label_offsets) if there is XY
    tiling.
    """
    D, H, W = image_size
    offset_labels = uses_label_offsets(tiles, image_size, overlap)
    starts = defaultdict(list)
    for k, (idxs, _) in enumerate(tiles):
        starts[idxs[4]].append(k)
    # k -> (tile, label offset)
    open_tiles = {}
    mask_types_seen = set()
    for z in range(D):
        for k in [k for k in open_tiles if tiles[k][0][5] <= z]:
            del open_tiles[k]
        if starts.get(z):
            opened = [tiles[k][1]() for k in starts[z]]
            for tile in opened:
                mask_type = getattr(tile, "meta_mask_type", None)
                if mask_type is not None:
                    mask_types_seen.add(mask_type)
            if len(mask_types_seen) > 1:
                raise ValueError(
                    f"Inconsistent mask types found across mask files: {mask_types_seen}. "
                    "All mask files must have the same mask type."
                )
            # NOTE: tiles starting together are assumed to share their z-range
            offsets = label_offsets(opened) if offset_labels else [0] * len(opened)
            open_tiles.update(zip(starts[z], zip(opened, offsets)))
        plane = np.zeros((H, W), dtype=WORKING_DTYPE)
        for k in sorted(open_tiles):
            tile, offset = open_tiles[k]
            x0, x1, y0, y1, z0, _ = tiles[k][0]
            t = np.asarray(tile[z - z0], dtype=plane.dtype).reshape(y1 - y0, x1 - x0)
            if overlap:
                # Just sum, naive method
                plane[y0:y1, x0:x1] += t
            else:
                if offset:
                    # offset < LABEL_MODULUS, so this wraps as label_offsets does
                    t[t > 0] += plane.dtype.type(offset)
                plane[y0:y1, x0:x1] = t
        yield plane


def infer_mask_type(planes) -> str:
    """aiod_rle.check_mask_type over all planes: binary if <= 2 unique values."""
    values = set()
    for plane in planes:
        values.update(np.unique(plane).tolist())
        if len(values) > 2:
            return "instance"
    return "binary"


def write_rle(planes, save_path: str, mask_type: str, metadata: dict):
    """Encode each (H, W) plane and save them as one RLE file."""
    rle = []
    for plane in planes:
        rle.extend(aiod_rle.encode(plane, mask_type=mask_type, metadata={})[:-1])
    rle.append({"metadata": {**metadata, "mask_type": mask_type}})
    aiod_rle.save_encoding(rle=rle, fpath=save_path)


def write_tiff(
    make_planes,
    shape: tuple[int, ...],
    save_path: str,
    binary: bool,
    metadata: dict,
    dtype=None,
    max_val: int | None = None,
):
    """Write the planes from make_planes() as TIFF pages.

    Binary masks are written as uint8 0/255. Otherwise the pages use dtype,
    or the smallest dtype fitting max_val, the planes' maximum. Without
    either, the maximum takes an extra pass over make_planes().
    """
    if binary:
        dtype = np.uint8

        def to_page(plane):
            return (plane > 0) * np.uint8(255)

    else:
        if dtype is None:
            if max_val is None:
                max_val = 0
                for plane in make_planes():
                    max_val = max(max_val, int(plane.max()))
            dtype = check_dtype(None, max_val=max_val)

        def to_page(plane):
            return plane.astype(dtype, copy=False)

    # ImageJ TIFFs hold at most uint16. Postprocessing can number more labels
    # than that (connect_sam no longer wraps them). Writing plain TIFFs for
    # uint32 is postponed (AIOD-383) until this case is seen in practice.
    if np.dtype(dtype).itemsize > 2:
        raise ValueError(
            "The combined mask has more than 65,535 labels, which TIFF output "
            "cannot hold. Rerun with RLE output (output_format = 'rle'), and "
            "please report this case to the AIoD team."
        )

    def pages():
        for plane in make_planes():
            page = to_page(plane)
            yield page

    # metadata dict is serialised as JSON into the TIFF ImageDescription tag
    tifffile.imwrite(
        save_path, pages(), shape=shape, dtype=dtype, metadata=metadata, imagej=True
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mask-fname", required=True, help="Mask save filename")
    parser.add_argument("--output-dir", required=True, help="Mask output directory")
    parser.add_argument(
        "--masks",
        required=True,
        nargs="+",
        help="Masks to combine",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model used to generate masks",
    )
    parser.add_argument(
        "--image-size",
        nargs=3,
        type=int,
        required=True,
        help="Size of the image stack, in array (i.e. D x H x W) format.",
    )
    parser.add_argument(
        "--overlap",
        required=True,
        nargs=3,
        help="Overlap in each dimension (default is 0). Assumed H x W x D.",
    )
    parser.add_argument(
        "--postprocess",
        required=False,
        action="store_true",
        help="Run postprocessing on the masks",
    )
    parser.add_argument(
        "--iou-threshold",
        required=False,
        type=float,
        default=0.8,
        help="IoU threshold for aligning masks (in SAM)",
    )
    parser.add_argument(
        "--output-format",
        required=False,
        default="rle",
        choices=["rle", "tiff"],
        help="Output format for the combined masks ('rle' or 'tiff')",
    )
    parser.add_argument(
        "--output-mask-type",
        required=False,
        default="instance",
        choices=["auto", "binary", "instance"],
        help="Mask type of the combined output ('binary' or 'instance')",
    )
    parser.add_argument(
        "--preprocess-config",
        required=True,
        help=(
            "Path to a JSON file of the run's full params.preprocess config "
            "(same file preprocessImage receives); used with --prep-hash to "
            "recover e.g. the downsample factor for output metadata."
        ),
    )
    parser.add_argument(
        "--prep-hash",
        required=False,
        default="",
        help="Hash identifying this image's preprocessing branch, empty if none",
    )
    parser.add_argument(
        "--image-id",
        required=True,
        help="Image identity this mask belongs to, used to verify --mask-fname",
    )
    parser.add_argument(
        "--param-hash",
        required=True,
        help="Run hash the pipeline resolved, used to verify --mask-fname",
    )

    cli_args = parser.parse_args()

    # getMaskName in main.nf has to build the mask filename independently -
    # Nextflow needs output patterns before the script runs, which Groovy cannot
    # get from Python. Check the two agree rather than trusting they do: a silent
    # divergence writes masks that aiod_napari's watcher never matches.
    expected_fname = get_mask_name(
        run_hash=cli_args.param_hash,
        image_id=cli_args.image_id,
        prep_hash=cli_args.prep_hash or None,
    )
    if cli_args.mask_fname != expected_fname:
        raise ValueError(
            f"Mask filename from the pipeline ('{cli_args.mask_fname}') does not "
            f"match the one aiod_utils builds ('{expected_fname}'). "
            "getMaskName in main.nf has drifted from aiod_utils.io.get_mask_name - "
            "update both to the same format."
        )

    mem_used = psutil.Process(os.getpid()).memory_info().rss / (1024.0**3)
    print(f"Memory used before loading stack: {mem_used:.2f} GB")
    image_size = tuple(cli_args.image_size)
    is_overlap = sum(float(val) for val in cli_args.overlap) > 0
    tiles = [
        (extract_idxs_from_fname(mask_path), partial(RLETile.load, mask_path))
        for mask_path in cli_args.masks
    ]
    # Mask type from the first file: as recorded, and as decoded
    first_tile = RLETile.load(cli_args.masks[0])
    mask_type_from_file = first_tile.meta_mask_type
    decoded_mask_type = first_tile.mask_type
    del first_tile

    def make_planes():
        return iter_combined_slices(tiles, image_size, overlap=is_overlap)

    out_shape = image_size[1:] if image_size[0] == 1 else image_size
    print(f"Combined masks shape: {out_shape}")
    output_format = cli_args.output_format.lower()
    # Resolve the output mask type before postprocessing. For TIFF, 'auto'
    # takes the type recorded in the substacks. For RLE, the recorded type
    # wins over the CLI value; if neither is known it is inferred at the end.
    if output_format == "tiff":
        resolved_mask_type = (
            mask_type_from_file
            if cli_args.output_mask_type == "auto"
            else cli_args.output_mask_type
        )
    else:
        resolved_mask_type = mask_type_from_file or (
            cli_args.output_mask_type if cli_args.output_mask_type != "auto" else None
        )
    # Postprocessing only relabels the foreground, so a binary output is
    # the same with or without it
    postprocess = cli_args.postprocess and resolved_mask_type != "binary"
    if cli_args.postprocess and not postprocess:
        print("Output is binary: skipping postprocessing, it would not change it")
    # dtype of the postprocessed planes, as master's dense result had it
    out_dtype = None
    if postprocess:
        print("Postprocessing masks...")
        if cli_args.model == "sam" or cli_args.model == "sam2":
            if image_size[0] > 1:
                linker = SAMLinker(make_planes, iou_threshold=cli_args.iou_threshold)
                make_planes, out_dtype = linker.planes, linker.dtype
            else:
                # A single slice has nothing to link. It is written as master
                # wrote its dense copy, so only its dtype changes
                max_val = max(int(plane.max()) for plane in make_planes())
                out_dtype = dense_dtype(
                    len(cli_args.masks) == 1, decoded_mask_type, max_val
                )
        else:
            components = ConnectedComponents(make_planes)
            make_planes, out_dtype = components.planes, components.dtype

    # Save the masks
    save_path = get_combined_mask_name(cli_args.mask_fname, output_format)
    # Get downsample factor for metadata if used.
    # NOTE: Our Napari plugin uses this as an identifier to rescale for visualization
    # Recover this branch's preprocessing set from the run's full config by
    # matching prep_hash
    preprocess_methods = get_preprocess_methods(
        cli_args.preprocess_config, cli_args.prep_hash
    )
    downsample_factor = (
        get_downsample_factor(methods=preprocess_methods)
        if preprocess_methods
        else None
    )
    metadata = (
        {"downsample_factor": downsample_factor}
        if downsample_factor is not None
        else {}
    )
    if output_format == "tiff":
        write_tiff(
            make_planes,
            out_shape,
            save_path,
            # Binary masks are written as uint8 0/255 for clean display
            binary=resolved_mask_type == "binary",
            metadata=metadata,
            dtype=out_dtype,
            # Known without decoding when nothing overlaps
            max_val=(
                combined_max(tiles, image_size)
                if not postprocess
                and not is_overlap
                and resolved_mask_type != "binary"
                else None
            ),
        )
    else:
        if resolved_mask_type is None:
            resolved_mask_type = infer_mask_type(make_planes())
        write_rle(make_planes(), save_path, resolved_mask_type, metadata)
    # Remove the (symlinked) individual masks now that they are combined
    for mask_path in cli_args.masks:
        (Path(cli_args.output_dir) / mask_path).unlink()
