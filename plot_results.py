import matplotlib.pyplot as plt
import numpy as np
import pickle
import os
from datasets.kitti import KITTI
from datasets.utils import euler_to_rotation


def save_trajectory(poses, sequence, save_dir):
    """
    Save predicted poses in .txt file
    Args:
        poses {ndarray}: list with all 4x4 pose matrix
        sequence {str}: sequence of KITTI dataset
        save_dir {str}: path to save pose
    """
    # create directory
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    output_filename = os.path.join(save_dir, "{}.txt".format(sequence))
    with open(output_filename, "w") as f:
        for pose in poses:
            pose = pose.flatten()[:12]
            line = " ".join([str(x) for x in pose]) + "\n"
            f.write(line)


def post_processing(pred_poses, args):
    """
    Aggregate overlapped window predictions into per-frame relative poses.

    pred_poses shape: (num_windows, window_size-1, 6)
    window i predicts relative motions:
      (start->start+1), (start+1->start+2), ..., (start+ws-2 -> start+ws-1)
    where start = i * stride, stride = window_size - overlap.

    Returns:
      rel_poses: (L-1, 6) aggregated relative poses for every adjacent frame pair.
    """
    ws = int(args["window_size"])
    pred_poses = np.asarray(pred_poses)

    # ws==2 special case: each window has exactly 1 relative pose
    if ws == 2:
        return pred_poses.reshape(-1, 6).astype(np.float32)

    # Prefer explicit overlap from args.pkl if present
    overlap = int(args["overlap"]) if "overlap" in args else (ws - 1)
    stride = ws - overlap
    if stride <= 0:
        raise ValueError(f"Invalid overlap={overlap} for window_size={ws}")

    num_windows = int(pred_poses.shape[0])
    if num_windows <= 0:
        raise ValueError("pred_poses has zero windows")

    # total covered relative motions count (L-1):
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
        # should not happen, but prevents division by zero
        missing = np.where(cnt.squeeze(-1) == 0)[0]
        raise RuntimeError(f"post_processing produced uncovered indices: {missing[:20]} ...")

    return (acc / cnt).astype(np.float32)
def recover_trajectory_and_poses(poses):
    """
    Integrate relative poses into absolute poses.

    poses: (L-1, 6) relative motions between adjacent frames (normalized)
    Returns:
      predicted_poses: list of length L (includes identity pose for frame 0)
      predicted_trajectory: list of length L
    """
    poses = np.asarray(poses)
    predicted_poses = []
    predicted_trajectory = []

    # frame 0 pose (identity)
    T = np.eye(4)
    predicted_poses.append(T.copy())
    predicted_trajectory.append(T[:3, 3].copy())

    for i in range(len(poses)):
        angles = poses[i, :3]
        t = poses[i, 3:]

        # undo normalization (keep same constants as original code)
        mean_angles = np.array([1.7061e-5, 9.5582e-4, -5.5258e-5])
        std_angles  = np.array([2.8256e-3, 1.7771e-2, 3.2326e-3])
        mean_t      = np.array([-8.6736e-5, -1.6038e-2, 9.0033e-1])
        std_t       = np.array([2.5584e-2, 1.8545e-2, 3.0352e-1])

        x, y, z = np.multiply(angles, std_angles) + mean_angles
        t = np.multiply(t, std_t) + mean_t

        R = np.asarray(euler_to_rotation(x, y, z, seq='zyx'))
        T_r = np.concatenate(
            (np.concatenate([R, np.reshape(t, (3, 1))], axis=1),
             [[0.0, 0.0, 0.0, 1.0]]),
            axis=0
        )

        T = np.dot(T, T_r)
        predicted_poses.append(T.copy())
        predicted_trajectory.append(T[:3, 3].copy())

    return predicted_poses, predicted_trajectory

  

if __name__ == "__main__":
  
    ckpt_path = r"model3"
    ckpt_name = "checkpoint_model3_exp20"
    sequences = ["03", "04", "05", "06", "07", "10"]

    # read hyperparameters and configuration
    with open(os.path.join(ckpt_path, "args.pkl"), 'rb') as f:
        args = pickle.load(f)
    f.close()

    ckpt_path = os.path.join(ckpt_path, ckpt_name)
    args["checkpoint_path"] = ckpt_path

    # plot trajectory and ground truth
    for sequence in sequences:
        # read ground test data and predicted poses
        pred_path = os.path.join(args["checkpoint_path"], "pred_poses_{}.npy".format(sequence))
        pred_poses = np.load(pred_path)

        # post processing and recover trajectory
        poses = post_processing(pred_poses, args)
        pred_poses, pred_trajectory = recover_trajectory_and_poses(poses)

        # After predicted_poses computed:
        assert len(pred_poses) >= 1, "predicted_poses empty"
        
        save_trajectory(pred_poses, sequence, 
                        save_dir=os.path.join(args["checkpoint_path"], "pred_poses"))

        # get ground truth trajectories
        # get ground truth trajectories (frame-level) from poses txt
        gt_txt = os.path.join(args["data_dir"], "poses", f"{sequence}.txt")
        gt_mat = np.loadtxt(gt_txt).reshape(-1, 12)   # (L, 12) 3x4 per row
        gt_xyz = gt_mat[:, [3, 7, 11]]               # (L, 3) translation x,y,z

        assert len(pred_poses) == len(gt_xyz), f"len(pred)={len(pred_poses)} != len(gt)={len(gt_xyz)}"

        plt.figure()
        pred_trajectory = np.asarray(pred_trajectory)
        plt.plot([x[0] for x in pred_trajectory], [z[2] for z in pred_trajectory], "b")  # plot estimated trajectory
        plt.plot(gt_xyz[:, 0], gt_xyz[:, 2], "r")  # ground truth trajectory  # plot ground truth trajectory
        plt.grid()
        plt.title("VO - Seq {}".format(sequence))
        plt.xlabel("Translation in x direction [m]")
        plt.ylabel("Translation in z direction [m]")
        plt.legend(["estimated", "ground truth"]);

        # create checkpoints folder
        if not os.path.exists(os.path.join(args["checkpoint_path"], "plots")):
            os.makedirs(os.path.join(args["checkpoint_path"], "plots"))
        plt.savefig(os.path.join(args["checkpoint_path"], "plots", "pred_traj_{}.png".format(sequence)))
  