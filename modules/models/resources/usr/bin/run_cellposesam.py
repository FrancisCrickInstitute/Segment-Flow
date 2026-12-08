import warnings
from pathlib import Path

import numpy as np
import torch
import yaml
from cellpose import models
from model_utils import get_device
from utils import create_argparser_inference, get_model_name_type, load_img, save_masks


def set_axes(img: np.ndarray, config: dict) -> np.ndarray:
    """Lay out a CZYX image as Cellpose 4 accepts it, setting the matching axes

    Cellpose 4 rejects a z_axis unless it runs in 3D, which it also does when
    stitch_threshold > 0. Planes segmented independently are passed as a ZCYX
    batch instead.
    """
    if img.shape[1] == 1:
        config["do_3D"] = False
        if config["stitch_threshold"] > 0:
            warnings.warn(
                f"Single slice: ignoring stitch_threshold={config['stitch_threshold']}",
                stacklevel=2,
            )
            config["stitch_threshold"] = 0.0
        config["channel_axis"], config["z_axis"] = 0, None
        return img[:, 0]
    if config["do_3D"] or config["stitch_threshold"] > 0:
        config["channel_axis"], config["z_axis"] = 0, 1
        return img
    config["channel_axis"], config["z_axis"] = 1, None
    return img.transpose(1, 0, 2, 3)


def run_cellpose(
    save_dir: Path | str,
    save_name: str,
    idxs: list[int, ...],
    config: dict,
    model_chkpt: str,
    device: torch.device,
    output_mask_type: str,
):
    # NOTE: This is just a link to the Cellpose-SAM model, but circumvents Cellpose's fixed model location
    # Initialize Cellpose-SAM model
    cp_model = models.CellposeModel(
        device=device,
        pretrained_model=str(Path(model_chkpt).readlink()),
    )
    # Extract model config arguments
    # NOTE: rescale and channels not used anymore
    # NOTE: more than 3 channels not used
    masks, _, _ = cp_model.eval(
        img,
        batch_size=config["batch_size"],
        flow_threshold=config["flow_threshold"],
        cellprob_threshold=config["cellprob_threshold"],
        z_axis=config["z_axis"],
        channel_axis=config["channel_axis"],
        do_3D=config["do_3D"],
        anisotropy=config["anisotropy"],
        stitch_threshold=config["stitch_threshold"],
        min_size=config["min_size"],
        max_size_fraction=config["max_size_fraction"],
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
    img = set_axes(img, config)

    device = get_device(model_type=get_model_name_type(cli_args.model_type))

    run_cellpose(
        save_dir=cli_args.output_dir,
        save_name=cli_args.mask_fname,
        idxs=cli_args.idxs,
        config=config,
        model_chkpt=cli_args.model_chkpt,
        device=device,
        output_mask_type=cli_args.output_mask_type
        if cli_args.output_mask_type != "auto"
        else "instance",
    )
