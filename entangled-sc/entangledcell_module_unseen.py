import os

import torch
import pytorch_lightning as pl

import numpy as np

from torch.distributions import Normal
from geo_metrics.metric_factory import natural_gradient_force
import math
from train_utils import make_aligned_clusters
from eval import wasserstein
import json


class EntangledNetTrainBaseUnseen(pl.LightningModule):
    def __init__(
        self,
        args,
        bias_net, # input bias net
        data_manifold_metric,
        timepoint_data,
        ot_sampler=None,
        vel_conditioned=False,
    ):
        super().__init__()
        self.args = args

        self.ot_sampler = ot_sampler

        self.bias_net = bias_net

        self.data_manifold_metric = data_manifold_metric

        self.target_measure = PathObjective(args)
        self.automatic_optimization = False
        if args.training:
            self.replay = ReplayBuffer(args)

        self.dt = float(1.0 / args.num_steps)
        self.std = (2.0 * args.kT / (args.friction * self.dt)) ** 0.5
        self.log_prob = Normal(0, self.std).log_prob
        self.timepoint_data = timepoint_data
        self.vel_conditioned = vel_conditioned

    # returns the bias force given the position, velocity and target
    def forward(self, pos, vel, target):
        if self.vel_conditioned:
            return self.bias_net(pos, vel, target)

        return self.bias_net(pos, target)

    def _sample(self, x0, x1, metric_samples):
        """
        Simulate first-order velocity dynamics

        x0: initial positions of batch (B, N, g)
        x1: final positions of batch (B, N, g)
        """
        device = x0.device

        B, N, G = x0.shape
        T = self.args.num_steps

        gamma = float(self.args.friction)
        kT = float(getattr(self.args, "kT", 0.0))

        positions = torch.empty((B, T+1, N, G), dtype=x0.dtype, device=device)
        forces = torch.empty((B, T, N, G), dtype=x0.dtype, device=device)
        biases = torch.empty((B, T, N, G), dtype=x0.dtype, device=device)

        # set initial positions
        positions[:, 0] = x0
        pos = x0.clone()

        target_positions = x1.clone().to(device, dtype=x0.dtype)

        for t_idx in range(T):
            if t_idx == 0:
                velocity = torch.zeros_like(pos)
            else:
                velocity = (pos - positions[:, t_idx-1]) / self.dt


            F_nat, _ = natural_gradient_force(self.data_manifold_metric,
                                           pos,
                                           metric_samples,
                                           t_idx,
                                           )

            base_force =  F_nat # unbiased base force
            # learned bias force
            if self.vel_conditioned:
                bias_force = self.bias_net(pos.detach(),
                                        velocity.detach(),
                                        target_positions.detach()).detach()
            else:
                bias_force = self.bias_net(pos.detach(),
                                           target_positions.detach()).detach()

            if kT > 0:
                xi = torch.randn_like(pos) * ((2.0 * kT * self.dt / gamma) ** 0.5)
            else:
                xi = 0.0

            pos = pos + (self.dt / gamma) * (base_force + bias_force) + xi

            positions[:, t_idx + 1] = pos.clone()
            forces[:, t_idx] = base_force.clone()
            biases[:, t_idx] = bias_force.clone()

        log_tpm, log_ri = self.target_measure(positions, target_positions, forces)

        if self.training:
            log_proposal = self.target_measure.unbiased_path_measure(positions, forces + biases)
            log_weight = log_tpm - log_proposal
            self.replay.add_ranked((positions.detach(),
                                    target_positions.detach(),
                                    forces.detach(),
                                    log_tpm.detach(),
                                    log_ri.detach(),
                                    log_weight.detach()))

            for i in range(B):
                np.save(f"{self.args.save_dir}/positions/{i}.npy", positions[i].detach().cpu().numpy())

        return positions, target_positions, forces, log_tpm, log_ri

    def _compute_loss(self):
        positions, target_positions, base_forces, log_tpm, log_ri = self.replay.sample()
        # shapes: pos (B,T+1,N,G), tgt (B,N,G), base_forces (B,T,N,G)

        B, T, N, G = base_forces.shape
        v = (positions[:, 1:] - positions[:, :-1]) / self.dt          # (B,T,N,G)

        # rebuild bias per step for correct mean
        x_t = positions[:, :-1].reshape(-1, N, G)
        previous_v = torch.cat([torch.zeros_like(v[:, :1]), v[:, :-1]], dim=1)
        v_t = previous_v.reshape(-1, N, G)  # reshape velocity to match other tensors
        tgt_t = target_positions[:, None].expand(-1, T, N, G).reshape(-1, N, G)

        if self.vel_conditioned:
            B_t = self.bias_net(x_t, v_t, tgt_t).view(B, T, N, G)
        else:
            B_t = self.bias_net(x_t, tgt_t).view(B, T, N, G)

        log_bpm = self.target_measure.unbiased_path_measure(positions, base_forces + B_t)

        # control variate
        cv = self.args.control_variate
        if cv == "global":
            log_z = self.bias_net.log_z
        elif cv == "local":
            log_z = (log_tpm - log_bpm).mean().detach()
        elif cv == "zero":
            log_z = 0.0
        else: raise ValueError(cv)

        # ce objective
        if self.args.objective == "ce":
            # CE weights are applied when drawing paths from the replay buffer.
            loss = -log_bpm.mean()

        else:  # lv loss
            loss = (log_z + log_bpm - log_tpm).pow(2).mean()

        return loss, log_ri.mean()

    def training_step(self, batch, batch_idx):
        epoch = self.current_epoch

        main_batch = batch[0]["train_samples"][0]
        metric_batch = batch[0]["metric_samples"][0]

        x0s = main_batch["x0"][0]
        x1s = main_batch["x1_1"][0] # train on cluster 1
        N   = self.args.num_particles

        x0_clusters, x1_clusters, idx1 = \
            make_aligned_clusters(
                self.ot_sampler, x0s, x1s, N, num_clusters=self.args.num_samples,
            )

        sample_pairs = [(metric_batch[0], metric_batch[1])]

        self._sample(x0_clusters, x1_clusters, sample_pairs)

        # timesteps from 0 to 1
        self.timesteps = torch.linspace(0.0, 1.0, len(main_batch["x0"])).tolist()
        optimizer = self.optimizers()
        loss_total = torch.zeros((), device=self.device)
        reward_total = torch.zeros_like(loss_total)
        for _ in range(self.args.trains_per_rollout):
            optimizer.zero_grad()
            loss, mean_log_ri = self._compute_loss()
            self.manual_backward(loss)
            self.clip_gradients(optimizer, gradient_clip_val=self.args.max_grad_norm)
            optimizer.step()
            loss_total += loss.detach()
            reward_total += mean_log_ri.detach()
        loss = loss_total / self.args.trains_per_rollout
        mean_log_ri = reward_total / self.args.trains_per_rollout

        self.log(
            "train/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        self.log(
            "train/mean_log_ri",
            mean_log_ri,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

        return loss

    def validation_step(self, batch, batch_idx):
        main_batch = batch[0]["val_samples"][0]
        metric_batch = batch[0]["metric_samples"][0]

        x0s = main_batch["x0"][0]
        x1s = main_batch["x1_1"][0] # validate on single branch
        N   = self.args.num_particles

        x0_clusters, x1_clusters, idx1 = \
            make_aligned_clusters(
                self.ot_sampler, x0s, x1s, N, num_clusters=self.args.num_samples,
            )

        sample_pairs = [(metric_batch[0], metric_batch[1])]

        _, _, _, _, reward = self._sample(x0_clusters, x1_clusters, sample_pairs)


        self.log(
            "val/mean_log_ri",
            reward.mean(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )


    def configure_optimizers(self):
        exclude = {id(self.bias_net.log_z)}
        params_except = [p for p in self.bias_net.parameters() if id(p) not in exclude]
        optimizer = torch.optim.Adam(
            [
                {"params": [self.bias_net.log_z], "lr": self.args.log_z_lr},
                {"params": params_except, "lr": self.args.policy_lr},
            ]
        )

        return optimizer

class EntangledNetTrainCellUnseen(EntangledNetTrainBaseUnseen):
    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        samples = batch[0]["test_samples"][0]
        initial = samples["x0"][0]
        target = samples["x1_1"][0]
        starts, targets, _ = make_aligned_clusters(
            self.ot_sampler, initial, target, self.args.num_particles, replace=True,
            num_clusters=self.args.num_samples,
        )
        paths, _, _, _, _ = self._sample(starts, targets, metric_samples=None)
        np.save(os.path.join(self.args.save_dir, "test_paths.npy"), paths.cpu().numpy())
        metrics = {}
        for timepoint in range(1, 8):
            key = "t7_0" if timepoint == 7 else f"t{timepoint}"
            reference = self.timepoint_data[key].to(paths.device)
            frame = round(timepoint * self.args.num_steps / 7)
            simulated = paths[:, frame].flatten(end_dim=1)
            distance = float(wasserstein(simulated, reference, power=1))
            metrics[f"t{timepoint}"] = distance
            self.log(f"test/W1/t{timepoint}", distance, batch_size=len(paths))

        with open(os.path.join(self.args.save_dir, "wasserstein.json"), "w") as output:
            json.dump(metrics, output, indent=2)


class ReplayBuffer:
    def __init__(self, args):
        BZ, T, N, G = args.buffer_size, args.num_steps, args.num_particles, args.dim
        self.positions = torch.zeros((BZ, T+1, N, G), device=args.device)
        self.target_positions = torch.zeros((BZ, N,   G), device=args.device)
        self.forces = torch.zeros((BZ, T,   N, G), device=args.device)
        self.log_tpm = torch.zeros((BZ,), device=args.device)
        self.log_weights = torch.zeros_like(self.log_tpm)
        self.weighted = args.objective == "ce"
        self.rewards = torch.zeros((BZ,), device=args.device)
        self.batch_size, self.buffer_size, self.count = args.batch_size, args.buffer_size, 0

    def add_ranked(self, data):
        positions, target_positions, forces, log_tpm, rewards, log_weights = data
        # concat existing + new, keep top by reward
        if self.count > 0:
            pos = torch.cat([self.positions[:self.count], positions], dim=0)
            tgt = torch.cat([self.target_positions[:self.count], target_positions], dim=0)
            frc = torch.cat([self.forces[:self.count], forces], dim=0)
            ltp = torch.cat([self.log_tpm[:self.count], log_tpm], dim=0)
            rwd = torch.cat([self.rewards[:self.count], rewards], dim=0)
            log_weights = torch.cat([self.log_weights[:self.count], log_weights])
        else:
            pos, tgt, frc, ltp, rwd = positions, target_positions, forces, log_tpm, rewards
        k = min(self.buffer_size, pos.size(0))
        top_vals, top_idx = torch.topk(rwd, k=k, largest=True, sorted=False)
        self.positions[:k] = pos.index_select(0, top_idx)
        self.target_positions[:k] = tgt.index_select(0, top_idx)
        self.forces[:k] = frc.index_select(0, top_idx)
        self.log_tpm[:k] = ltp.index_select(0, top_idx)
        self.rewards[:k] = top_vals
        self.log_weights[:k] = log_weights.index_select(0, top_idx)
        self.count = k

    def sample(self):
        assert self.count > 0, "buffer is empty"
        if self.weighted:
            probabilities = self.log_weights[:self.count].softmax(dim=0)
            idx = torch.multinomial(probabilities, self.batch_size, replacement=True)
        else:
            idx = torch.randint(0, self.count, (self.batch_size,), device=self.positions.device)
        return (
            self.positions[idx], self.target_positions[idx],
            self.forces[idx], self.log_tpm[idx], self.rewards[idx],
        )

### PATH OBJECTIVE ###
class PathObjective:
    def __init__(self, args):
        self.dt = float(1.0 / args.num_steps)
        self.gamma = args.friction
        self.kT = getattr(args, "kT", 0.0)
        self.sigma_v = math.sqrt(2.0 * self.kT / (self.gamma * self.dt))
        self.log_prob = Normal(0.0, self.sigma_v).log_prob
        self.sigma = args.sigma

    def __call__(self, positions, target_positions, base_forces):
        log_upm = self.unbiased_path_measure(positions, base_forces)
        log_ri = self.relaxed_indicator(positions, target_positions)
        return log_upm + log_ri, log_ri

    def unbiased_path_measure(self, positions, base_forces):
        v = (positions[:, 1:] - positions[:, :-1]) / self.dt # (B,T,N,G)

        means = base_forces / self.gamma # (B,T,N,G)
        resid = v - means
        return self.log_prob(resid).sum((1, 2, 3))

    def relaxed_indicator(self, positions, target_positions):
        terminal = positions[:, -1]
        error = (terminal - target_positions).square().sum(dim=(-2, -1))
        return -error / (2 * self.sigma**2)
