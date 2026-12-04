### Adapted from Metric Flow Matching (https://github.com/kkapusniak/metric-flow-matching)

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from geo_metrics.rbf_unseen import RBFNetwork

def manifold_metric_diag(data_manifold_metric, position, metric_samples, timestep):

    B, N, G = position.shape
    x_flat = position.reshape(B*N, G)  # (B*N, G)
    M_flat = data_manifold_metric.calculate_metric(x_flat, metric_samples, timestep)  # (B*N, G)
    return M_flat.view(B, N, -1)  # reshape back


def natural_gradient_force(
    data_manifold_metric, position, metric_samples, timestep=0,
    eps=1e-6
):
    with torch.enable_grad():
        position_grad = position.detach().requires_grad_(True)
        metric = manifold_metric_diag(data_manifold_metric, position_grad, metric_samples, timestep=0)
        potential = (metric + eps).log().sum()
        grad_potential, = torch.autograd.grad(potential, position_grad)
    M_dd = metric.detach()
    u = -grad_potential / (M_dd + eps)

    speed_M = torch.sqrt((u.pow(2) * M_dd.detach()).sum(dim=-1, keepdim=True).clamp_min(1e-24))  # (B,N,1)

    return u, speed_M


class DataManifoldMetric:
    def __init__(self, args, datamodule):
        self.args = args
        self.datamodule = datamodule
        self.rbf_network = None

    def calculate_metric(self, x_t, samples, current_timestep):
        if self.rbf_network is None:
            args = self.args
            self.rbf_network = RBFNetwork(
                n_centers=args.n_centers,
                kappa=args.kappa,
                lr=args.metric_lr,
                args=args,
            )
            stop = pl.callbacks.EarlyStopping(
                monitor="MetricModel/val_loss_learn_metric",
                patience=args.metric_patience,
                mode="min",
            )
            trainer = pl.Trainer(
                max_epochs=args.metric_epochs,
                accelerator=args.accelerator,
                devices=[torch.device(args.device).index or 0] if args.accelerator == "gpu" else 1,
                logger=WandbLogger() if args.wandb else False,
                num_sanity_val_steps=0,
                enable_checkpointing=False,
                callbacks=[stop],
            )
            trainer.fit(self.rbf_network, self.datamodule)
            self.rbf_network.to(args.device).eval().requires_grad_(False)
        return self.rbf_network.compute_metric(
            x_t, epsilon=self.args.rho, alpha=self.args.alpha_metric,
        )
