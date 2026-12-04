### Adapted from Metric Flow Matching (https://github.com/kkapusniak/metric-flow-matching)

import pytorch_lightning as pl
import torch
from sklearn.cluster import KMeans
import numpy as np


class RBFNetwork(pl.LightningModule):
    def __init__(self, n_centers, kappa, lr, args):
        super().__init__()
        self.K = n_centers
        self.clustering_model = KMeans(n_clusters=n_centers, random_state=args.seed)
        self.kappa = kappa
        self.last_val_loss = torch.tensor(0.0)
        self.lr = lr
        self.W = torch.nn.Parameter(torch.rand(n_centers, args.dim))
        self.args = args
        self.register_buffer("C", torch.empty(n_centers, args.dim))
        self.register_buffer("lamda", torch.empty(n_centers))

    def on_before_zero_grad(self, *args, **kwargs):
        self.W.data = torch.clamp(self.W.data, min=0.0001)

    def on_train_start(self):
        batch = next(iter(self.trainer.datamodule.train_dataloader()))
        pooled = torch.cat(batch[0]["metric_samples"][0]).numpy()
        self.clustering_model.fit(pooled)
        centers = self.clustering_model.cluster_centers_
        variances = np.array([
            ((pooled[self.clustering_model.labels_ == index] - center) ** 2).mean()
            for index, center in enumerate(centers)
        ])
        self.C.copy_(torch.from_numpy(centers))
        self.lamda.copy_(torch.from_numpy(0.5 / (self.kappa**2 * variances.clip(min=1e-12))))

    def forward(self, x):
        dist2 = torch.cdist(x, self.C).square()
        return torch.exp(-0.5 * self.lamda * dist2) @ self.W

    def training_step(self, batch, batch_idx):
        pooled = torch.cat(batch[0]["metric_samples"][0])
        indices = torch.randint(len(pooled), (self.args.batch_size,), device=pooled.device)
        inputs = pooled[indices]

        loss = ((1 - self.forward(inputs)) ** 2).mean()
        self.log(
            "MetricModel/train_loss_learn_metric",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        main_batch = batch[0]["val_samples"][0]

        x0 = main_batch["x0"][0]
        if not self.args.unseen:
            x1 = main_batch["x1"][0]
            inputs = torch.cat([x0, x1], dim=0).to(self.device)
        else:
            x1_1 = main_batch["x1_1"][0]
            inputs = torch.cat([x0, x1_1], dim=0).to(self.device)

        h = self.forward(inputs)

        loss = ((1 - h) ** 2).mean()
        self.log(
            "MetricModel/val_loss_learn_metric",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        self.last_val_loss = loss.detach()
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

    def compute_metric(self, x, alpha=1, epsilon=1e-2):
        if epsilon < 0:
            epsilon = max((1 - self.last_val_loss.item()) / abs(epsilon), 1e-6)
        return (self(x) + epsilon).pow(-alpha)
