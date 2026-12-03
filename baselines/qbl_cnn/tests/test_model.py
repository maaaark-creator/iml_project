import torch

from quickdraw.model import QuickDrawCNN


def test_model_returns_one_logit_per_class():
    model = QuickDrawCNN(num_classes=15, channels=[8, 16, 32], dropout=0.0)
    output = model(torch.rand(4, 1, 64, 64))
    assert output.shape == (4, 15)
    assert torch.isfinite(output).all()

