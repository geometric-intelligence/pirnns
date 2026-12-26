"""Lightning wrapper for transformer-timescale sequence models."""

from __future__ import annotations

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerSequenceLightning(L.LightningModule):
    """Train a causal sequence model with component-wise diagnostics."""

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float,
        weight_decay: float = 0.0,
        optimizer_name: str = "adam",
        use_lr_scheduler: bool = False,
        lr_step_size: int = 1000,
        lr_scheduler_gamma: float = 1.0,
        sgld_beta: float = 2000.0,
        sgld_add_noise: bool = True,
        clark_loss_scaling: bool = True,
        prediction_mode: str = "last",
        loss_function: str = "mse",
        n_components: int | None = None,
    ) -> None:
        super().__init__()
        optimizer_name = optimizer_name.lower()
        if optimizer_name not in {"adam", "sgld"}:
            raise ValueError("optimizer_name must be 'adam' or 'sgld'")
        if weight_decay < 0.0:
            raise ValueError("weight_decay must be nonnegative")
        self.model = model
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.optimizer_name = optimizer_name
        self.use_lr_scheduler = bool(use_lr_scheduler)
        self.lr_step_size = int(lr_step_size)
        self.lr_scheduler_gamma = float(lr_scheduler_gamma)
        self.sgld_beta = float(sgld_beta)
        self.sgld_add_noise = bool(sgld_add_noise)
        self.clark_loss_scaling = bool(clark_loss_scaling)
        if prediction_mode not in {"all", "last"}:
            raise ValueError("prediction_mode must be 'all' or 'last'")
        self.prediction_mode = prediction_mode
        loss_function = loss_function.lower()
        if loss_function not in {"mse", "cross_entropy"}:
            raise ValueError("loss_function must be 'mse' or 'cross_entropy'")
        self.loss_function = loss_function
        self.n_components = None if n_components is None else int(n_components)
        if self.loss_function == "cross_entropy":
            if self.n_components is None or self.n_components <= 0:
                raise ValueError(
                    "n_components is required for categorical diagnostics"
                )
            vocabulary_size = int(getattr(model, "output_size", 0))
            if vocabulary_size != 2**self.n_components:
                raise ValueError(
                    "categorical HMM vocabulary must equal 2**n_components"
                )
            token_ids = torch.arange(vocabulary_size, dtype=torch.long)
            shifts = torch.arange(self.n_components, dtype=torch.long)
            bit_table = ((token_ids[:, None] >> shifts[None, :]) & 1).float()
            self.register_buffer("token_bit_table", bit_table, persistent=False)

    @property
    def task_loss_scale(self) -> float:
        gamma = getattr(self.model, "output_coupling_gamma", None)
        if gamma is None or not self.clark_loss_scaling:
            return 1.0
        return 0.5 * self.model.d_model * gamma**2

    def _losses(
        self, outputs: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.loss_function == "cross_entropy":
            task_loss = F.cross_entropy(
                outputs.reshape(-1, outputs.shape[-1]), targets.reshape(-1).long()
            )
            probabilities = torch.softmax(outputs, dim=-1)
            bit_probabilities = torch.einsum(
                "btv,vk->btk", probabilities, self.token_bit_table
            ).clamp(1e-7, 1.0 - 1e-7)
            target_bits = self.token_bit_table[targets.long()]
            per_channel = -(
                target_bits * torch.log(bit_probabilities)
                + (1.0 - target_bits) * torch.log1p(-bit_probabilities)
            ).mean(dim=(0, 1))
            return task_loss, per_channel
        per_channel = ((outputs - targets) ** 2).mean(dim=(0, 1))
        return per_channel.mean(), per_channel

    def _accuracies(
        self, outputs: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.loss_function == "cross_entropy":
            probabilities = torch.softmax(outputs, dim=-1)
            bit_probabilities = torch.einsum(
                "btv,vk->btk", probabilities, self.token_bit_table
            )
            target_bits = self.token_bit_table[targets.long()]
            per_channel = (
                (bit_probabilities >= 0.5) == (target_bits >= 0.5)
            ).float().mean(dim=(0, 1))
            token_accuracy = (
                outputs.argmax(dim=-1) == targets.long()
            ).float().mean()
            return token_accuracy, per_channel
        per_channel = (
            (torch.sign(outputs) == torch.sign(targets)).float().mean(dim=(0, 1))
        )
        return per_channel.mean(), per_channel

    def _select_predictions(
        self, outputs: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.prediction_mode == "last":
            return outputs[:, -1:, :], targets[:, -1:, :]
        return outputs, targets

    def _objective(self, task_loss: torch.Tensor) -> torch.Tensor:
        objective = self.task_loss_scale * task_loss
        if self.weight_decay:
            squared_norm = sum(
                (parameter**2).sum() for parameter in self.model.parameters()
            )
            objective = objective + self.weight_decay * squared_norm
        return objective

    def _log_batch(self, prefix: str, batch) -> torch.Tensor:
        inputs, _aux_info, targets = batch
        outputs = self.model(inputs)
        outputs, targets = self._select_predictions(outputs, targets)
        task_loss, per_channel = self._losses(outputs, targets)
        objective = self._objective(task_loss)
        on_step = prefix == "train"
        self.log(
            f"{prefix}_loss",
            task_loss,
            on_step=on_step,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            f"{prefix}_objective",
            objective,
            on_step=on_step,
            on_epoch=True,
            sync_dist=True,
        )
        for index, loss in enumerate(per_channel):
            self.log(
                f"{prefix}_loss_channel_{index}",
                loss,
                on_step=on_step,
                on_epoch=True,
                sync_dist=True,
            )

        accuracy, per_channel_accuracy = self._accuracies(outputs, targets)
        self.log(
            f"{prefix}_accuracy",
            accuracy,
            on_step=on_step,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        for index, channel_accuracy in enumerate(per_channel_accuracy):
            self.log(
                f"{prefix}_accuracy_channel_{index}",
                channel_accuracy,
                on_step=on_step,
                on_epoch=True,
                sync_dist=True,
            )
        return objective if prefix == "train" else task_loss

    def training_step(self, batch, batch_idx=0) -> torch.Tensor:
        return self._log_batch("train", batch)

    def validation_step(self, batch, batch_idx=0) -> torch.Tensor:
        return self._log_batch("val", batch)

    def configure_optimizers(self):
        if self.optimizer_name == "adam":
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=0.0,
            )
        else:
            from learning_dynamics.optimizers import SGLD

            optimizer = SGLD(
                self.model.parameters(),
                lr=self.learning_rate,
                beta=self.sgld_beta,
                add_noise=self.sgld_add_noise,
            )
        if not self.use_lr_scheduler:
            return optimizer
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.lr_step_size,
            gamma=self.lr_scheduler_gamma,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
