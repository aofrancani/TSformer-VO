import argparse
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from datasets.utils import euler_to_rotation


def parse_args():
    parser = argparse.ArgumentParser(description="Plot trajectories from predicted TSformer-VO poses")
    parser.add_argument("--checkpoint_dir", default="model3", help="Directory containing args.pkl and predictions")
    parser.add_argument(
        "--checkpoint_names",
        nargs="+",
        default=None,
        help="Checkpoint names without .pth. If not set, uses --scan_ckpts",
    )
    parser.add_argument("--scan_ckpts", action="store_true", help="Scan all .pth names and plot those with predictions")
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["03", "04", "05", "06", "07", "10"],
        help="KITTI sequence list to plot",
    )
    parser.add_argument("--data_dir", default="data", help="KITTI data root that contains poses/")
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


def save_trajectory(poses, sequence, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    output_filename = os.path.join(save_dir, f"{sequence}.txt")
    with open(output_filename, "w") as f:
        for pose in poses:
            pose = pose.flatten()[:12]
            line = " ".join([str(x) for x in pose]) + "\n"
            f.write(line)


def post_processing(pred_poses, args):
    ws = int(args["window_size"])
    pred_poses = np.asarray(pred_poses)

    if ws == 2:
        return pred_poses.reshape(-1, 6).astype(np.float32)

    overlap = int(args["overlap"]) if "overlap" in args else (ws - 1)
    stride = ws - overlap
    if stride <= 0:
        raise ValueError(f"Invalid overlap={overlap} for window_size={ws}")

    num_windows = int(pred_poses.shape[0])
    if num_windows <= 0:
        raise ValueError("pred_poses has zero windows")

    out_len = (num_windows - 1) * stride + (ws - 1)

    acc = np.zeros((out_len, 6), dtype=np.float64)
    cnt = np.zeros((out_len, 1), dtype=np.float64)

    for i in range(num_windows):
        base = i * stride
        for k in range(ws - 1):
            j = base + k
            if 0 <= j < out_len:
                acc[j] += pred_poses[i, k]
                cnt[j] += 1

    if np.any(cnt == 0):
        missing = np.where(cnt.squeeze(-1) == 0)[0]
        raise RuntimeError(f"post_processing produced uncovered indices: {missing[:20]} ...")

    return (acc / cnt).astype(np.float32)


def recover_trajectory_and_poses(poses):
    poses = np.asarray(poses)
    predicted_poses = []
    predicted_trajectory = []

    T = np.eye(4)
    predicted_poses.append(T.copy())
    predicted_trajectory.append(T[:3, 3].copy())

    for i in range(len(poses)):
        angles = poses[i, :3]
        t = poses[i, 3:]

        mean_angles = np.array([1.7061e-5, 9.5582e-4, -5.5258e-5])
        std_angles = np.array([2.8256e-3, 1.7771e-2, 3.2326e-3])
        mean_t = np.array([-8.6736e-5, -1.6038e-2, 9.0033e-1])
        std_t = np.array([2.5584e-2, 1.8545e-2, 3.0352e-1])

        x, y, z = np.multiply(angles, std_angles) + mean_angles
        t = np.multiply(t, std_t) + mean_t

        R = np.asarray(euler_to_rotation(x, y, z, seq="zyx"))
        T_r = np.concatenate(
            (
                np.concatenate([R, np.reshape(t, (3, 1))], axis=1),
                [[0.0, 0.0, 0.0, 1.0]],
            ),
            axis=0,
        )

        T = np.dot(T, T_r)
        predicted_poses.append(T.copy())
        predicted_trajectory.append(T[:3, 3].copy())

    return predicted_poses, predicted_trajectory


def main():
    cli_args = parse_args()
    checkpoint_dir = Path(cli_args.checkpoint_dir)

    with open(checkpoint_dir / "args.pkl", "rb") as f:
        args = pickle.load(f)

    args["data_dir"] = cli_args.data_dir

    checkpoint_names = resolve_checkpoints(checkpoint_dir, cli_args.checkpoint_names, cli_args.scan_ckpts)

    for ckpt_name in checkpoint_names:
        ckpt_pred_dir = checkpoint_dir / ckpt_name
        for sequence in cli_args.sequences:
            pred_path = ckpt_pred_dir / f"pred_poses_{sequence}.npy"
            if not pred_path.exists():
                print(f"[WARN] Missing prediction file: {pred_path}")
                continue

            pred_poses = np.load(pred_path)
            poses = post_processing(pred_poses, args)
            pred_poses_abs, pred_trajectory = recover_trajectory_and_poses(poses)

            save_trajectory(pred_poses_abs, sequence, save_dir=ckpt_pred_dir / "pred_poses")

            gt_txt = os.path.join(args["data_dir"], "poses", f"{sequence}.txt")
            gt_mat = np.loadtxt(gt_txt).reshape(-1, 12)
            gt_xyz = gt_mat[:, [3, 7, 11]]

            assert len(pred_poses_abs) == len(gt_xyz), (
                f"len(pred)={len(pred_poses_abs)} != len(gt)={len(gt_xyz)}"
            )

            plt.figure()
            pred_trajectory = np.asarray(pred_trajectory)
            plt.plot([x[0] for x in pred_trajectory], [z[2] for z in pred_trajectory], "b")
            plt.plot(gt_xyz[:, 0], gt_xyz[:, 2], "r")
            plt.grid()
            plt.title(f"VO - Seq {sequence} | {ckpt_name}")
            plt.xlabel("Translation in x direction [m]")
            plt.ylabel("Translation in z direction [m]")
            plt.legend(["estimated", "ground truth"])

            plots_dir = ckpt_pred_dir / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(plots_dir / f"pred_traj_{sequence}.png")
            plt.close()


if __name__ == "__main__":
    main()
