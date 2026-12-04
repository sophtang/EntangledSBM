import os

import torch

from entangledcell_module_unseen import EntangledNetTrainCellUnseen

from dataloaders.veres_single_data import SingleBranchVeresDataModule

from geo_metrics.metric_factory import DataManifoldMetric
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning import Trainer

from torchcfm.optimal_transport import OTPlanSampler
from parser import parse_args
from bias import BiasForceTransformer, BiasForceTransformerNoVel

def main():

    args = parse_args()

    args.training = True
    args.accelerator = "gpu" if args.device.startswith("cuda") else "cpu"
    os.makedirs(f"{args.save_dir}/positions", exist_ok=True)

    torch.manual_seed(args.seed)

    ot_sampler = (
        OTPlanSampler(method=args.optimal_transport_method)
        if args.optimal_transport_method != "None"
        else None
    )

    if args.data_name != "veres":
        raise ValueError("The pancreatic beta-cell workflow requires the Veres configuration")
    datamodule = SingleBranchVeresDataModule(args=args)

    # data manifold metrics
    data_manifold_metric = DataManifoldMetric(
        args=args,
        datamodule=datamodule,
    )

    if args.vel_conditioned:
        bias_net = BiasForceTransformer(args)
    else:
        print("Using no velocity conditioned model")
        bias_net = BiasForceTransformerNoVel(args)

    timepoint_data = datamodule.get_timepoint_data()

    entangled_train = EntangledNetTrainCellUnseen(
        args=args, bias_net=bias_net, data_manifold_metric=data_manifold_metric,
        timepoint_data=timepoint_data, ot_sampler=ot_sampler,
        vel_conditioned=args.vel_conditioned,
    )

    wandb_logger = (
        WandbLogger(project="entangled-cell", name=args.run_name, config=vars(args))
        if args.wandb else False
    )

    trainer = Trainer(
        max_epochs=args.num_rollouts,
        logger=wandb_logger,
        num_sanity_val_steps=0,
        default_root_dir=args.root_dir,
        gradient_clip_val=None,
        accelerator=args.accelerator,
        devices=[torch.device(args.device).index or 0] if args.accelerator == "gpu" else 1,
        limit_train_batches=1,
        limit_val_batches=1,
        inference_mode=False,
    )

    trainer.fit(
        entangled_train, datamodule=datamodule
    )
    trainer.test(entangled_train, datamodule=datamodule)

if __name__ == "__main__":
    main()