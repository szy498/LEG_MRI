"""Formal nested-validation trainers; all metrics/logs belong to their actual run folder."""
import json
import os
import random
from pathlib import Path
from time import time

import numpy as np
import torch
from torch.nn import functional as F
from torch._dynamo import OptimizedModule
from torch.utils.tensorboard import SummaryWriter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerIMAT15 import nnUNetTrainerIMAT15
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from formal_networks import build_dfa, build_official_transunet


class BoundaryLoader(nnUNetDataLoader):
    def __init__(self, *args, boundary_probability=0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.boundary_probability = boundary_probability

    def get_bbox(self, data_shape, force_fg, class_locations, overwrite_class=None, verbose=False):
        boundary = class_locations["imat_sat_interface"]
        ordinary = {k:v for k,v in class_locations.items() if k != "imat_sat_interface"}
        if force_fg and np.random.uniform() < self.boundary_probability and len(boundary):
            return super().get_bbox(data_shape, True, {1:boundary}, overwrite_class=1)
        return super().get_bbox(data_shape, force_fg, ordinary, overwrite_class, verbose)


class FormalTrainer(nnUNetTrainerIMAT15):
    kind = "dfa"
    transformer = True
    auxiliary = True
    gates = True
    belt = True
    boundary_probability = 0.3
    imat_ce = 1.35

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.seed = int(os.environ.get("FORMAL_SEED", 20261120 + (int(fold) if fold != "all" else 100)))
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        self.early_stop_patience = 50
        self.early_stop_min_delta = 0.001
        self.num_iterations_per_epoch = 250
        self.num_val_iterations_per_epoch = 50
        self.num_epochs = 1000
        self.refit_schedule = None
        if fold == "all":
            self.refit_schedule = json.loads(Path(os.environ["FORMAL_REFIT_SCHEDULE"]).read_text())
            self.num_epochs = len(self.refit_schedule["learning_rates"])
        self.best_epoch_completed = 0

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        if cls.kind == "nnunet":
            return nnUNetTrainer.build_network_architecture(plans_manager, configuration_manager,
                num_input_channels, num_output_channels, enable_deep_supervision)
        if cls.kind == "official_transunet":
            return build_official_transunet(configuration_manager, num_input_channels,
                                           num_output_channels, enable_deep_supervision)
        return build_dfa(configuration_manager, num_input_channels, num_output_channels,
                         enable_deep_supervision, cls.transformer, cls.auxiliary, cls.gates)

    def set_deep_supervision_enabled(self, enabled):
        model = self.network._orig_mod if isinstance(self.network, OptimizedModule) else self.network
        if self.kind == "official_transunet":
            model._deep_supervision = enabled
        elif self.kind == "nnunet":
            model.decoder.deep_supervision = enabled
        else:
            model.deep_supervision = enabled

    def _build_loss(self):
        bt = super()._build_loss()
        compound = bt.loss if self.enable_deep_supervision else bt
        compound.ce.weight = torch.tensor([1, self.imat_ce, 1, 1, 1], dtype=torch.float32, device=self.device)
        if self.auxiliary:
            ba = DC_and_CE_loss(dict(batch_dice=self.configuration_manager.batch_dice, smooth=1e-5,
                do_bg=False, ddp=False), {}, weight_ce=1, weight_dice=1, ignore_label=None,
                dice_class=MemoryEfficientSoftDiceLoss)
            levels = len(self._get_deep_supervision_scales())
            weights = np.array([1/(2**(levels-1-i)) for i in range(levels)], dtype=np.float64)
            weights[:levels-2] *= 0.1
            self.loss_ba = DeepSupervisionWrapper(ba, weights/weights.sum())
        return bt

    def ba_targets(self, targets):
        out = []
        for target in targets:
            deep = (target == 1) | (target == 3) | (target == 4)
            ba = torch.zeros_like(target)
            ba[target == 2] = 1
            ba[deep] = 2
            if self.belt:
                expanded = F.max_pool3d(deep.float(), kernel_size=3, stride=1, padding=1) > 0.5
                ba[expanded & (target == 2)] = 2
            out.append(ba)
        return out

    def train_step(self, batch):
        if not self.auxiliary:
            return super().train_step(batch)
        data = batch["data"].to(self.device, non_blocking=True)
        target = [x.to(self.device, non_blocking=True) for x in batch["target"]]
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            bt, ba = self.network(data)
            loss = self.loss(bt, target) + 0.25 * self.loss_ba(ba, self.ba_targets(target))
        self.grad_scaler.scale(loss).backward()
        self.grad_scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()
        return {"loss":loss.detach().cpu().numpy()}

    def get_dataloaders(self):
        self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch = self.configuration_manager.patch_size
        scales = self._get_deep_supervision_scales()
        rotation, dummy2d, initial_patch, mirrors = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        tr_transforms = self.get_training_transforms(patch, rotation, scales, mirrors, dummy2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm, is_cascaded=False,
            foreground_labels=self.label_manager.foreground_labels, regions=None, ignore_label=None)
        va_transforms = self.get_validation_transforms(scales, is_cascaded=False,
            foreground_labels=self.label_manager.foreground_labels, regions=None, ignore_label=None)
        train, val = self.get_tr_and_val_datasets()
        tr_loader = BoundaryLoader(train, self.batch_size, initial_patch, patch, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent, transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling, boundary_probability=self.boundary_probability)
        va_loader = BoundaryLoader(val, self.batch_size, patch, patch, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent, transforms=va_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling, boundary_probability=0)
        workers = int(os.environ.get("FORMAL_DA_WORKERS", "16"))
        tr = NonDetMultiThreadedAugmenter(tr_loader, transform=None, num_processes=workers,
            num_cached=8, seeds=[self.seed+i for i in range(workers)], pin_memory=True, wait_time=0.002)
        va = NonDetMultiThreadedAugmenter(va_loader, transform=None, num_processes=4,
            num_cached=4, seeds=[self.seed+100+i for i in range(4)], pin_memory=True, wait_time=0.002)
        next(tr); next(va)
        return tr, va

    def initialize(self):
        super().initialize()
        self.run_id = os.environ.get("FORMAL_RUN_ID", self.__class__.__name__ + "_" + str(self.fold))
        self.events = SummaryWriter(str(Path(self.output_folder) / "tensorboard" / self.run_id), flush_secs=5)
        self.print_to_log_file("Formal run", self.run_id, "seed", self.seed,
                               "parameters", sum(p.numel() for p in self.network.parameters()))
        Path(self.output_folder,"model_info.json").write_text(json.dumps(dict(run_id=self.run_id,
            parameters=sum(p.numel() for p in self.network.parameters()), batch=self.batch_size,
            patch=list(self.configuration_manager.patch_size), seed=self.seed, imat_ce=self.imat_ce,
            auxiliary=self.auxiliary, transformer=self.transformer, kind=self.kind,
            attention=self.gates if self.auxiliary else False, safety_belt=self.belt if self.auxiliary else False,
            boundary_probability=self.boundary_probability, updates_per_epoch=self.num_iterations_per_epoch),indent=2))

    def on_train_epoch_start(self):
        torch.cuda.reset_peak_memory_stats(self.device)
        if self.refit_schedule:
            for group in self.optimizer.param_groups:
                group["lr"] = self.refit_schedule["learning_rates"][self.current_epoch]
        self.lr_used = self.optimizer.param_groups[0]["lr"]
        super().on_train_epoch_start()

    def on_epoch_end(self):
        # Early stopping uses inner-validation patch pseudo Dice only.
        score = float(self.logger.get_value("dice_per_class_or_region", step=-1)[0])
        if self.best_imat is None or score >= self.best_imat + self.early_stop_min_delta:
            self.best_epoch_completed = self.current_epoch + 1
        super().on_epoch_end()
        self.write_epoch_record()

    def write_epoch_record(self):
        row = dict(run_id=self.run_id, epoch_completed=self.current_epoch, learning_rate_used=self.lr_used,
            best_epoch_completed=self.best_epoch_completed, best_imat=self.best_imat,
            patience_used=self.epochs_without_improvement,
            train_loss=float(self.logger.get_value("train_losses", step=-1)),
            epoch_seconds=self.logger.get_value("epoch_end_timestamps", step=-1)-self.logger.get_value("epoch_start_timestamps", step=-1),
            optimizer_updates=self.current_epoch*self.num_iterations_per_epoch,
            sampled_patches=self.current_epoch*self.num_iterations_per_epoch*self.batch_size,
            peak_allocated_gib=torch.cuda.max_memory_allocated(self.device)/1024**3,
            peak_reserved_gib=torch.cuda.max_memory_reserved(self.device)/1024**3)
        if not self.refit_schedule:
            row["inner_pseudo_dice"] = [float(x) for x in self.logger.get_value("dice_per_class_or_region", step=-1)]
            row["validation_loss"] = float(self.logger.get_value("val_losses", step=-1))
        with (Path(self.output_folder)/"epochs.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n")
        for key, value in row.items():
            if isinstance(value, (int, float)):
                self.events.add_scalar(key, value, self.current_epoch)
        if "inner_pseudo_dice" in row:
            for tissue, value in zip(["IMAT", "SAT", "muscle", "bone"], row["inner_pseudo_dice"]):
                self.events.add_scalar("inner/"+tissue, value, self.current_epoch)
        self.events.flush()

    def save_checkpoint(self, filename):
        model = self.network._orig_mod if isinstance(self.network, OptimizedModule) else self.network
        checkpoint = dict(network_weights=model.state_dict(), optimizer_state=self.optimizer.state_dict(),
            grad_scaler_state=self.grad_scaler.state_dict(), logging=self.logger.get_checkpoint(),
            _best_ema=self._best_ema, current_epoch=self.current_epoch+1, init_args=self.my_init_kwargs,
            trainer_name=self.__class__.__name__, inference_allowed_mirroring_axes=self.inference_allowed_mirroring_axes,
            lr_scheduler_state=self.lr_scheduler.state_dict(),
            early_stopping=dict(best_imat=self.best_imat, epochs_without_improvement=self.epochs_without_improvement,
                patience=50, min_delta=0.001, best_epoch_completed=self.best_epoch_completed))
        torch.save(checkpoint, filename)
        Path(self.output_folder, "selection.json").write_text(json.dumps(dict(
            best_epoch_completed=self.best_epoch_completed, best_imat=self.best_imat,
            patience_used=self.epochs_without_improvement, stage="refit" if self.refit_schedule else "inner_validation"), indent=2))

    def load_checkpoint(self, filename):
        nnUNetTrainer.load_checkpoint(self, str(filename))
        checkpoint = torch.load(filename, map_location="cpu", weights_only=False)
        self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state"])
        stopping = checkpoint["early_stopping"]
        self.best_imat = stopping["best_imat"]
        self.epochs_without_improvement = stopping["epochs_without_improvement"]
        self.best_epoch_completed = stopping["best_epoch_completed"]
        self.should_stop = self.epochs_without_improvement >= 50
        log = Path(self.output_folder,"epochs.jsonl")
        if log.exists():
            kept = [line for line in log.read_text().splitlines()
                    if json.loads(line)["epoch_completed"] <= self.current_epoch]
            log.write_text("".join(line+"\n" for line in kept))

    def run_training(self):
        if self.refit_schedule is None:
            return super().run_training()
        self.on_train_start()
        for _ in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start(); self.on_train_epoch_start()
            outputs = [self.train_step(next(self.dataloader_train)) for _ in range(self.num_iterations_per_epoch)]
            self.on_train_epoch_end(outputs)
            self.logger.log("epoch_end_timestamps", time(), self.current_epoch)
            self.print_to_log_file("Refit epoch", self.current_epoch+1, "loss",
                                   float(self.logger.get_value("train_losses", step=-1)))
            if (self.current_epoch+1) % 10 == 0:
                self.save_checkpoint(str(Path(self.output_folder)/"checkpoint_latest.pth"))
            self.current_epoch += 1
            self.write_epoch_record()
        self.on_train_end()

    def on_train_end(self):
        super().on_train_end()
        self.events.close()


class nnUNetTrainerFormalNNUNet(FormalTrainer):
    kind = "nnunet"
    transformer = False
    auxiliary = False
    boundary_probability = 0
    imat_ce = 1.0


class nnUNetTrainerFormalCNNBT(FormalTrainer):
    transformer = False
    auxiliary = False


class nnUNetTrainerFormalTransUNet(FormalTrainer):
    kind = "official_transunet"
    auxiliary = False
    boundary_probability = 0
    imat_ce = 1.5


class nnUNetTrainerFormalCNNDFA(FormalTrainer):
    transformer = False


class nnUNetTrainerFormalTransBT(FormalTrainer):
    auxiliary = False


class nnUNetTrainerFormalTransDFA(FormalTrainer):
    pass


class nnUNetTrainerFormalNoGate(FormalTrainer):
    gates = False


class nnUNetTrainerFormalNoBelt(FormalTrainer):
    belt = False


class nnUNetTrainerFormalNoBoundary(FormalTrainer):
    boundary_probability = 0
