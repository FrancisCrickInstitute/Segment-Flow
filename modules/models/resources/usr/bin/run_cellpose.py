import warnings
from pathlib import Path

import numpy as np
import yaml
from cellpose import models
from model_utils import get_device
from utils import create_argparser_inference, get_model_name_type, load_img, save_masks


def set_axes(img: np.ndarray, config: dict) -> None:
    """Set the axes for a CZYX image, keeping the user's do_3D unless there is one slice"""
    config["channel_axis"], config["z_axis"] = 0, 1
    if img.shape[1] == 1:
        config["do_3D"] = False
        # Cellpose runs in 3D when stitch_threshold > 0, which fails on one slice
        if config["stitch_threshold"] > 0:
            warnings.warn(
                f"Single slice: ignoring stitch_threshold={config['stitch_threshold']}",
                stacklevel=2,
            )
            config["stitch_threshold"] = 0.0


def run_cellpose(
    save_dir: Path | str,
    save_name: str,
    idxs: list[int, ...],
    config: dict,
    output_mask_type: str,
):
    # Extract model config arguments
    masks, _, _, _ = cp_model.eval(
        img,
        diameter=config["diameter"],
        channels=config["channels"],
        batch_size=config["batch_size"],
        channel_axis=config["channel_axis"],
        z_axis=config["z_axis"],
        do_3D=config["do_3D"],
        anisotropy=config["anisotropy"],
        stitch_threshold=config["stitch_threshold"],
        cellprob_threshold=config["cellprob_threshold"],
        flow_threshold=config["flow_threshold"],
        niter=config["niter"],
        min_size=config["min_size"],
    )

    save_masks(Path(save_dir), save_name, masks, idxs=idxs, mask_type=output_mask_type)


if __name__ == "__main__":
    parser = create_argparser_inference()
    cli_args = parser.parse_args()

    with open(cli_args.model_config) as f:
        config = yaml.safe_load(f)

    # Load image and apply preprocessing if specified
    img = load_img(
        fpath=cli_args.img_path,
        idxs=cli_args.idxs,
        channels=cli_args.channels,
        num_slices=cli_args.num_slices,
        dim_order="CZYX",
    )
    set_axes(img, config)

    # Extract the segment and nucleus channels
    config["channels"] = [
        config["segment_channel"],
        config["nucleus_channel"],
    ]

    # Create the Cellpose model with available device
    cp_model = models.Cellpose(
        model_type=cli_args.model_type,
        device=get_device(model_type=get_model_name_type(cli_args.model_type)),
    )

    run_cellpose(
        save_dir=cli_args.output_dir,
        save_name=cli_args.mask_fname,
        idxs=cli_args.idxs,
        config=config,
        output_mask_type=cli_args.output_mask_type
        if cli_args.output_mask_type != "auto"
        else "instance",
    )
