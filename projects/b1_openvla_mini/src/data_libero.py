"""
projects/b1-openvla-mini/src/data_libero.py — LIBERO HDF5 data loader.
"""

import numpy as np


class LIBERODataset:
    """LIBERO dataset loader from HDF5 files."""

    def __init__(self, hdf5_path, rgb_size=224, action_chunk=8):
        import h5py
        self.file = h5py.File(hdf5_path, "r")
        self.rgb_size = rgb_size
        self.action_chunk = action_chunk
        self.episodes = list(self.file["data"].keys())

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        ep = self.file["data"][self.episodes[idx]]
        rgb = np.array(ep["obs"]["agentview_rgb"])  # [T, H, W, 3]
        state = np.array(ep["obs"]["robot_state"])  # [T, 7]
        actions = np.array(ep["actions"])  # [T, 7]
        instruction = ep["model_name"].decode("utf-8")

        # Create sliding windows
        samples = []
        for t in range(len(rgb) - self.action_chunk + 1):
            samples.append({
                "rgb": rgb[t:t + self.action_chunk],
                "state": state[t],
                "actions": actions[t:t + self.action_chunk],
                "instruction": instruction,
            })
        return samples

    def close(self):
        self.file.close()
