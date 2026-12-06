"""Regression tests for propagation of offline feature-distillation gradients."""

from types import SimpleNamespace

import torch
from torch import nn

from ultralytics.engine.trainer import BaseTrainer
from ultralytics.utils.AddLoss import FeatureLoss, get_channels


class SmallDetector(nn.Module):
    """Two feature stages followed by a supervised head, using the YOLO feature routing interface."""

    def __init__(self, width):
        super().__init__()
        self.model = nn.Sequential(
            nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.BatchNorm2d(width), nn.SiLU()),
            nn.Conv2d(width, width, 1),
            nn.Conv2d(width, 1, 1),
        )
        self.save = []
        for i, layer in enumerate(self.model):
            layer.i, layer.f = i, -1

    def forward(self, batch):
        loss = self.model(batch["img"]).square().mean()
        return loss, loss.detach()


def test_cwd_reaches_student_from_detection_forward():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        student, teacher = SmallDetector(4), SmallDetector(8)
        batch = {"img": torch.randn(2, 3, 8, 8)}
        layers = [0, 1]
        align = FeatureLoss(get_channels(student, layers), get_channels(teacher, layers))
        assert student.model[0][1].num_batches_tracked.item() == 0
        trainer = SimpleNamespace(model=student, model_t=teacher, distill_layers=layers,
                                  distillloss=align, logit_loss=False, distillonline=False)

        detection_loss, _ = student(batch)
        detection_grad = torch.autograd.grad(detection_loss, student.model[0][0].weight)[0]
        total, _ = BaseTrainer._distillation_loss(trainer, batch, weight=1.0)
        total.backward()

        assert trainer.featureloss > 0
        assert not torch.allclose(student.model[0][0].weight.grad, detection_grad)
        assert all(torch.isfinite(p.grad).all() for p in student.parameters())
        assert all(conv.weight.grad.abs().sum() > 0 for conv in align.align_module)
        assert all(p.grad is None for p in teacher.parameters())
        assert teacher.model[0][1].num_batches_tracked.item() == 0
        assert student.model[0][1].num_batches_tracked.item() == 2
