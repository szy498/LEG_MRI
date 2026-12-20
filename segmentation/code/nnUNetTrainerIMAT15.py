"""Single-GPU nnU-Net prelabel training with IMAT weighting and epoch-level stopping."""
import random
from pathlib import Path
from time import time
import numpy as np
import torch
from torch._dynamo import OptimizedModule
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerIMAT15(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        random.seed(20261120)
        np.random.seed(20261120)
        torch.manual_seed(20261120)
        super().__init__(plans, configuration, fold, dataset_json, device)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
        self.save_every = 10
        self.best_imat = None
        self.epochs_without_improvement = 0
        self.early_stop_patience = 30
        self.early_stop_min_delta = 0.001
        self.should_stop = False

    def configure_optimizers(self):
        optimizer, _ = super().configure_optimizers()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=10,
            threshold=0.001, threshold_mode='abs', min_lr=1e-5)
        return optimizer, scheduler

    def _build_loss(self):
        loss = super()._build_loss()
        compound = loss.loss if self.enable_deep_supervision else loss
        compound.ce.weight = torch.tensor([1.0, 1.5, 1.0, 1.0, 1.0], device=self.device)
        return loss

    def on_train_epoch_start(self):
        self.network.train()
        self.print_to_log_file('')
        self.print_to_log_file(f'Epoch {self.current_epoch}')
        self.print_to_log_file(f'Current learning rate: {self.optimizer.param_groups[0]["lr"]:.6g}')
        self.logger.log('lrs', self.optimizer.param_groups[0]['lr'], self.current_epoch)

    def on_epoch_end(self):
        self.logger.log('epoch_end_timestamps', time(), self.current_epoch)
        dice = self.logger.get_value('dice_per_class_or_region', step=-1)
        score = float(dice[0])
        self.print_to_log_file('train_loss', round(float(self.logger.get_value('train_losses',step=-1)),5))
        self.print_to_log_file('val_loss', round(float(self.logger.get_value('val_losses',step=-1)),5))
        self.print_to_log_file('Pseudo dice [IMAT, SAT, muscle, bone]', [round(float(x),5) for x in dice])
        self.print_to_log_file('Epoch time:', round(self.logger.get_value('epoch_end_timestamps',step=-1)
                              -self.logger.get_value('epoch_start_timestamps',step=-1),2),'s')
        improved = self.best_imat is None or score >= self.best_imat + self.early_stop_min_delta
        if improved:
            self.best_imat = score
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        self.lr_scheduler.step(score)
        self.should_stop = self.epochs_without_improvement >= self.early_stop_patience
        self.print_to_log_file(f'Early stopping: IMAT={score:.5f}, best={self.best_imat:.5f}, '
                              f'epochs without >=0.001 improvement={self.epochs_without_improvement}/30')
        if improved:
            self.save_checkpoint(str(Path(self.output_folder)/'checkpoint_best.pth'))
        if (self.current_epoch+1)%self.save_every==0 or self.should_stop:
            self.save_checkpoint(str(Path(self.output_folder)/'checkpoint_latest.pth'))
        self.logger.plot_progress_png(self.output_folder)
        self.current_epoch += 1

    def save_checkpoint(self, filename):
        model = self.network._orig_mod if isinstance(self.network,OptimizedModule) else self.network
        checkpoint = dict(network_weights=model.state_dict(), optimizer_state=self.optimizer.state_dict(),
            grad_scaler_state=self.grad_scaler.state_dict(), logging=self.logger.get_checkpoint(),
            _best_ema=self._best_ema, current_epoch=self.current_epoch+1, init_args=self.my_init_kwargs,
            trainer_name=self.__class__.__name__, inference_allowed_mirroring_axes=self.inference_allowed_mirroring_axes,
            lr_scheduler_state=self.lr_scheduler.state_dict(),
            early_stopping=dict(best_imat=self.best_imat,epochs_without_improvement=self.epochs_without_improvement,
                                patience=self.early_stop_patience,min_delta=self.early_stop_min_delta))
        torch.save(checkpoint,filename)

    def load_checkpoint(self, filename_or_checkpoint):
        super().load_checkpoint(filename_or_checkpoint)
        checkpoint = torch.load(filename_or_checkpoint,map_location='cpu',weights_only=False)
        self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state'])
        self.best_imat = checkpoint['early_stopping']['best_imat']
        self.epochs_without_improvement = checkpoint['early_stopping']['epochs_without_improvement']
        self.should_stop = self.epochs_without_improvement >= self.early_stop_patience

    def run_training(self):
        self.on_train_start()
        for epoch in range(self.current_epoch,self.num_epochs):
            if self.should_stop:
                break
            self.on_epoch_start()
            self.on_train_epoch_start()
            train_outputs = [self.train_step(next(self.dataloader_train)) for _ in range(self.num_iterations_per_epoch)]
            self.on_train_epoch_end(train_outputs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = [self.validation_step(next(self.dataloader_val)) for _ in range(self.num_val_iterations_per_epoch)]
                self.on_validation_epoch_end(val_outputs)
            self.on_epoch_end()
        if self.should_stop:
            self.print_to_log_file(f'Converged by the specified criterion at epoch {self.current_epoch}; best IMAT={self.best_imat:.5f}')
        self.on_train_end()
