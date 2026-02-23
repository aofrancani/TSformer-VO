import argparse
import os
from glob import glob
from pathlib import Path

from PIL import Image
from tqdm import tqdm

"""Convert KITTI sequence images from PNG (or mixed formats) to JPG.

Default directory layout:
|---data
    |---sequences
        |---00
            |---image_2
                |---000000.png
                |---000001.png
                |---...

Output will keep the same structure under --output_root.
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Convert KITTI images to JPG format")
    parser.add_argument("--input_root", default="data/sequences", help="Input KITTI sequences root")
    parser.add_argument("--output_root", default="data/sequences_jpg", help="Output root for converted JPG images")
    parser.add_argument(
        "--camera_ids",
        nargs="+",
        default=["2"],
        help="Camera ids to convert (e.g., 0 1 2 3)",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=[f"{i:02d}" for i in range(22)],
        help="KITTI sequence ids to convert",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=["png", "jpg", "jpeg"],
        help="Input extensions to include",
    )
    parser.add_argument("--quality", type=int, default=95, help="JPG quality (1-100)")
    return parser.parse_args()


def main():
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    for seq in args.sequences:
        for cam_id in args.camera_ids:
            in_dir = input_root / seq / f"image_{cam_id}"
            out_dir = output_root / seq / f"image_{cam_id}"
            out_dir.mkdir(parents=True, exist_ok=True)

            images = []
            for ext in args.extensions:
                images.extend(glob(os.path.join(in_dir.as_posix(), f"*.{ext}")))
            images = sorted(images)

            for img_path in tqdm(images, desc=f"Sequence {seq} image_{cam_id}"):
                img_name = Path(img_path).stem
                save_path = out_dir / f"{img_name}.jpg"
                img = Image.open(img_path).convert("RGB")
                img.save(save_path, quality=args.quality)


if __name__ == "__main__":
    main()
