"""Single-branch Veres data module.

Treats ALL cells at the final timepoint (t=7) as one endpoint distribution
(no Leiden clustering). Intermediate timepoints (t=1..t=6) are kept for
intermediate Wasserstein evaluation.

Key convention (compatible with EntangledNetTrainCellUnseen):
  - train: x0, x1_1
  - val:   x0, x1_1
  - test:  x0, x1_1, dataset
  - get_timepoint_data(): t0, t1..t6, t7_0 (single branch)
"""

import torch
import numpy as np
import pandas as pd
import pytorch_lightning as pl

from torch.utils.data import DataLoader, TensorDataset
from lightning.pytorch.utilities.combined_loader import CombinedLoader


class SingleBranchVeresDataModule(pl.LightningDataModule):
    def __init__(self, args):
        super().__init__()
        self.save_hyperparameters()

        self.data_path = args.data_path
        self.batch_size = args.batch_size
        self.max_dim = args.dim
        self.split_ratios = args.split_ratios
        self.args = args
        self.num_timesteps = 8  # t=0 .. t=7
        self._prepare_data()

    def _prepare_data(self):
        print("Preparing Veres cell data (single branch) in SingleBranchVeresDataModule")

        df = pd.read_csv(self.data_path)

        # Build dictionary of coordinates by time
        coords_by_t = {
            t: df.loc[df["samples"] == t, [f"x{i}" for i in range(1, self.max_dim + 1)]].values
            for t in sorted(df["samples"].unique())
        }
        if set(coords_by_t) != set(range(self.num_timesteps)):
            raise ValueError("Expected pancreatic beta-cell snapshots with labels 0 through 7")
        n0 = coords_by_t[0].shape[0]
        self.n_samples = n0
        final_t = max(coords_by_t.keys())

        print("Timepoint distribution:")
        for t in sorted(coords_by_t.keys()):
            print(f"  t={t}: {coords_by_t[t].shape[0]} points")

        x0 = torch.tensor(coords_by_t[0], dtype=torch.float32)
        x1 = torch.tensor(coords_by_t[final_t], dtype=torch.float32)
        self.coords_t0 = x0
        self.coords_final = x1
        self.final_t = final_t

        # intermediate timepoints (t=1 .. t=final_t-1)
        self.coords_intermediate = {}
        for t in sorted(coords_by_t.keys()):
            if t != 0 and t != final_t:
                self.coords_intermediate[t] = torch.tensor(
                    coords_by_t[t], dtype=torch.float32
                )

        # time labels (for visualization)
        time_labels_list = [np.zeros(len(x0))]
        for t in sorted(self.coords_intermediate.keys()):
            time_labels_list.append(np.full(len(self.coords_intermediate[t]), float(t)))
        time_labels_list.append(np.full(len(x1), float(final_t)))
        self.time_labels = np.concatenate(time_labels_list)

        # Train / val split on t=0
        split0 = int(n0 * self.split_ratios[0])
        if n0 - split0 < self.batch_size:
            split0 = max(0, n0 - self.batch_size)
        train_x0 = x0[:split0]
        val_x0 = x0[split0:]
        self.val_x0 = val_x0

        # Train / val split on t=final
        n1 = x1.shape[0]
        split1 = int(n1 * self.split_ratios[0])
        if n1 - split1 < self.batch_size:
            split1 = max(0, n1 - self.batch_size)
        train_x1 = x1[:split1]
        val_x1 = x1[split1:]

        w1 = lambda n: torch.full((n, 1), fill_value=1.0)

        # Training and validation use separate splits of the same endpoint.
        self.train_dataloaders = {
            "x0": DataLoader(TensorDataset(train_x0, w1(len(train_x0))),
                             batch_size=self.batch_size, shuffle=True, drop_last=True),
            "x1_1": DataLoader(TensorDataset(train_x1, w1(len(train_x1))),
                               batch_size=self.batch_size, shuffle=True, drop_last=True),
        }
        self.val_dataloaders = {
            "x0": DataLoader(TensorDataset(val_x0, w1(len(val_x0))),
                             batch_size=self.batch_size, shuffle=False, drop_last=True),
            "x1_1": DataLoader(TensorDataset(val_x1, w1(len(val_x1))),
                               batch_size=self.batch_size, shuffle=True, drop_last=True),
        }

        # Full dataset
        all_data = np.vstack([coords_by_t[t] for t in sorted(coords_by_t.keys())])
        self.dataset = torch.tensor(all_data, dtype=torch.float32)

        # Test dataloaders
        self.test_dataloaders = {
            "x0": DataLoader(TensorDataset(val_x0, w1(len(val_x0))),
                             batch_size=len(val_x0), shuffle=False, drop_last=False),
            "dataset": DataLoader(TensorDataset(self.dataset),
                                  batch_size=len(self.dataset), shuffle=False, drop_last=False),
            "x1_1": DataLoader(TensorDataset(x1, w1(len(x1))),
                               batch_size=len(x1), shuffle=False, drop_last=False),
        }

        # Partition the pooled coordinates by index without using time labels.
        pooled = self.dataset[torch.randperm(len(self.dataset))]
        self.metric_samples_dataloaders = [
            DataLoader(cells, batch_size=len(cells), shuffle=False)
            for cells in pooled.chunk(2)
        ]

    # --- DataLoader methods ---
    def train_dataloader(self):
        return CombinedLoader({
            "train_samples": CombinedLoader(self.train_dataloaders, mode="min_size"),
            "metric_samples": CombinedLoader(self.metric_samples_dataloaders, mode="min_size"),
        }, mode="max_size_cycle")

    def val_dataloader(self):
        return CombinedLoader({
            "val_samples": CombinedLoader(self.val_dataloaders, mode="min_size"),
            "metric_samples": CombinedLoader(self.metric_samples_dataloaders, mode="min_size"),
        }, mode="max_size_cycle")

    def test_dataloader(self):
        return CombinedLoader({
            "test_samples": CombinedLoader(self.test_dataloaders, mode="min_size"),
            "metric_samples": CombinedLoader(self.metric_samples_dataloaders, mode="min_size"),
        }, mode="max_size_cycle")

    # --- Timepoint data for visualization / validation hooks ---
    def get_timepoint_data(self):
        result = {
            't0': self.coords_t0,
            'time_labels': self.time_labels,
        }
        for t in sorted(self.coords_intermediate.keys()):
            result[f't{t}'] = self.coords_intermediate[t]
        result[f't{self.final_t}_0'] = self.coords_final  # single branch
        return result
