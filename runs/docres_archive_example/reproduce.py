"""Recreate both Section 10.5 image pairs with pretrained DocRes dewarping.

Adapted from ZZZHANG-jx/DocRes, commit d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560.
The geometric preprocessing is unchanged; inference uses CPU float32.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "docres_auto_text_trial"
sys.path[:0] = [str(SOURCE / "DocRes"), str(SOURCE / "DocRes/data/MBD")]
from models.restormer_arch import Restormer
from model.deep_lab_model.deeplab import DeepLab


def tensor(image):
    """Convert an HWC array to a one-image float32 tensor."""
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).float()


def load_weights(model, path, expected_hash):
    """Check that the checkpoint matches the recorded experiment, then load it."""
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    assert digest == expected_hash, f"Checkpoint differs from the recorded weights: {path}"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = {key.removeprefix("module."): value for key, value in checkpoint["model_state"].items()}
    model.load_state_dict(weights, strict=True)
    return model.eval()


def dewarp(image, segmenter, model):
    """Predict a document mask and sampling coordinates, then remap the original pixels."""
    height, width = image.shape[:2]

    # MBD locates the document automatically; there is no manually supplied ROI.
    small = cv2.resize(image, (448, 448))
    small = cv2.cvtColor(cv2.GaussianBlur(small, (15, 15), 0, 0), cv2.COLOR_BGR2RGB)
    prediction = segmenter(tensor(small / 255))[:, 0:1]
    mask = (F.interpolate(prediction, (height, width))[0, 0].numpy() * 255).astype(np.uint8)
    element = np.ones((3, 3))
    mask = cv2.erode(cv2.dilate(mask, element, iterations=3), element, iterations=3)
    mask[mask > 100] = 255
    mask[mask < 100] = 0

    # DocRes receives BGR image channels plus x, y and mask prompt channels.
    yy, xx = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    base = np.stack([xx, yy], axis=-1).astype(np.float32) / 256
    prompt = np.concatenate([base, cv2.resize(mask, (256, 256))[..., None] / 255], axis=2)
    masked = image.copy()
    masked[mask == 0] = 0
    inputs = np.concatenate([cv2.resize(masked, (256, 256)) / 255, prompt], axis=2)
    grid = model(tensor(inputs))[0, :2].permute(1, 2, 0).numpy() + base

    # Keep the recorded smoothing and bilinear sampling settings.
    for _ in range(15):
        grid = cv2.blur(grid, (3, 3), borderType=cv2.BORDER_REPLICATE)
    grid = (cv2.resize(grid, (width, height)) * (width, height)).astype(np.float32)
    return cv2.remap(image, grid[:, :, 0], grid[:, :, 1], cv2.INTER_LINEAR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=SOURCE,
                        help="Folder containing docres.pkl and mbd.pkl")
    parser.add_argument("--output", type=Path, default=ROOT / "rerun",
                        help="Destination for the two regenerated images")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    hashes = json.loads((ROOT / "model_protocol.json").read_text())["weights"]

    model = Restormer(inp_channels=6, out_channels=3, dim=48, num_blocks=[2, 3, 3, 4],
                      num_refinement_blocks=4, heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                      bias=False, LayerNorm_type="WithBias", dual_pixel_task=True)
    segmenter = DeepLab(num_classes=1, backbone="resnet", output_stride=16,
                        sync_bn=None, freeze_bn=False)
    model = load_weights(model, args.weights / "docres.pkl", hashes["docres.pkl"])
    segmenter = load_weights(segmenter, args.weights / "mbd.pkl", hashes["mbd.pkl"])

    cases = [("original.png", "docres.png"),
             ("negative_original.png", "negative_docres.png")]
    with torch.inference_mode():
        for original_file, restored_file in cases:
            image = cv2.imread(str(ROOT / original_file))
            restored = dewarp(image, segmenter, model)
            cv2.imwrite(str(args.output / restored_file), restored)
            recorded = cv2.imread(str(ROOT / restored_file))
            print(f"{original_file} -> {args.output / restored_file}", flush=True)
            print("Same pixels as recorded output:", np.array_equal(restored, recorded), flush=True)


if __name__ == "__main__":
    main()
