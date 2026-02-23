import argparse
import os
import pickle
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from tqdm import tqdm

from datasets.kitti import KITTI
from timesformer.models.vit import VisionTransformer


def parse_args():
    parser = argparse.ArgumentParser(description="Predict relative poses with TSformer-VO checkpoints")
    parser.add_argument("--checkpoint_dir", default="model3", help="Directory containing args.pkl and .pth checkpoints")
    parser.add_argument(
        "--checkpoint_names",
        nargs="+",
        default=None,
        help="Checkpoint names without .pth (e.g., checkpoint_best checkpoint_e40). If not set, uses --scan_ckpts",
    )
    parser.add_argument("--scan_ckpts", action="store_true", help="Scan and run all .pth files in checkpoint_dir")
    parser.add_argument("--data_path", default="data/sequences", help="KITTI sequences path")
    parser.add_argument("--gt_path", default="data/poses", help="KITTI poses path")
    parser.add_argument("--camera_id", default="2", help="KITTI camera id")
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["03", "04", "05", "06", "07", "10"],
        help="KITTI sequence list for inference",
    )
    parser.add_argument(
        "--image_extensions",
        nargs="+",
        default=["jpg", "jpeg", "png"],
        help="Frame file extensions to read in priority order",
    )
    return parser.parse_args()


def resolve_checkpoints(checkpoint_dir: Path, checkpoint_names, scan_ckpts: bool):
    if checkpoint_names:
        return checkpoint_names
    if scan_ckpts:
        names = sorted([p.stem for p in checkpoint_dir.glob("*.pth")])
        if not names:
            raise FileNotFoundError(f"No .pth checkpoints found in {checkpoint_dir}")
        return names
    raise ValueError("Provide --checkpoint_names or enable --scan_ckpts")


def build_model(model_params):
    return VisionTransformer(
        img_size=model_params["image_size"],
        num_classes=model_params["num_classes"],
        patch_size=model_params["patch_size"],
        embed_dim=model_params["dim"],
        depth=model_params["depth"],
        num_heads=model_params["heads"],
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        num_frames=model_params["num_frames"],
        attention_type=model_params["attention_type"],
    )


def main():
    cli_args = parse_args()
    checkpoint_dir = Path(cli_args.checkpoint_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(checkpoint_dir / "args.pkl", "rb") as f:
        args = pickle.load(f)

    model_params = args["model_params"]

    preprocess = transforms.Compose(
        [
            transforms.Resize((model_params["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.34721234, 0.36705238, 0.36066107],
                std=[0.30737526, 0.31515116, 0.32020183],
            ),
        ]
    )

    checkpoint_names = resolve_checkpoints(checkpoint_dir, cli_args.checkpoint_names, cli_args.scan_ckpts)

    for checkpoint_name in checkpoint_names:
        model = build_model(model_params)
        checkpoint = torch.load(checkpoint_dir / f"{checkpoint_name}.pth", map_location=torch.device(device))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        for sequence in cli_args.sequences:
            dataset = KITTI(
                data_path=cli_args.data_path,
                gt_path=cli_args.gt_path,
                camera_id=cli_args.camera_id,
                transform=preprocess,
                sequences=[sequence],
                window_size=args["window_size"],
                overlap=args["overlap"],
                image_extensions=tuple(cli_args.image_extensions),
            )
            test_loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)

            pred_poses = torch.zeros((1, args["window_size"] - 1, 6), device=device)
            with tqdm(test_loader, unit="batch") as batches:
                batches.set_description(f"{checkpoint_name} | Sequence {sequence}")
                for images, _ in batches:
                    images = images.to(device)
                    with torch.no_grad():
                        pred_pose = model(images.float())
                        pred_pose = torch.reshape(pred_pose, (args["window_size"] - 1, 6)).to(device)
                        pred_pose = pred_pose.unsqueeze(dim=0)
                        pred_poses = torch.concat((pred_poses, pred_pose), dim=0)

            pred_poses = pred_poses[1:, :, :].cpu().detach().numpy()

            save_dir = checkpoint_dir / checkpoint_name
            save_dir.mkdir(parents=True, exist_ok=True)
            np.save(save_dir / f"pred_poses_{sequence}.npy", pred_poses)


if __name__ == "__main__":
    main()
