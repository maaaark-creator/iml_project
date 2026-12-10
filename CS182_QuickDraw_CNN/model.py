import torch
from torch import nn


from data_pipeline import STROKE_FEATURE_DIM, TRAJECTORY_CHANNELS


ARCHITECTURES = ("baseline", "residual", "geometry", "trajectory", "multiscale")


class ResidualBlock(nn.Module):
    def __init__(self, channels, hidden_channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1), nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden_channels, channels, 1),
        )
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)

    def forward(self, features):
        return features + self.branch(features)


class TrajectoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(TRAJECTORY_CHANNELS, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(),
        )

    def forward(self, strokes):
        batch, steps = strokes.shape[:2]
        return self.layers(strokes.flatten(0, 1)).reshape(batch, steps, 32)


class MultiscaleImageCNN(nn.Module):
    def __init__(self, image_model, num_classes):
        super().__init__()
        # The first six layers include the second pooling operation.
        self.first_two_stages = image_model[:6]
        self.final_stage = image_model[6:]
        self.detail_classifier = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, num_classes),
        )
        nn.init.zeros_(self.detail_classifier[-1].weight)
        nn.init.zeros_(self.detail_classifier[-1].bias)

    def forward(self, images):
        detail = self.first_two_stages(images)
        return self.final_stage(detail) + self.detail_classifier(detail)


class GeometryCNN(nn.Module):
    def __init__(self, image_model, num_classes, trajectory=False):
        super().__init__()
        self.image_model = image_model
        if trajectory:
            self.stroke_encoder = TrajectoryEncoder()
        else:
            self.stroke_encoder = nn.Sequential(
                nn.Linear(STROKE_FEATURE_DIM, 32), nn.ReLU(),
                nn.Linear(32, 32), nn.ReLU(),
            )
        self.geometry_classifier = nn.Linear(64, num_classes, bias=False)
        nn.init.zeros_(self.geometry_classifier.weight)

    def forward(self, images, strokes, lengths):
        encoded = self.stroke_encoder(strokes)
        steps = torch.arange(strokes.size(1), device=strokes.device)
        valid = steps.unsqueeze(0) < lengths.unsqueeze(1)
        average = (encoded * valid.unsqueeze(2)).sum(dim=1) / lengths.unsqueeze(1)
        latest = encoded[torch.arange(len(lengths), device=lengths.device), lengths - 1]
        geometry_logits = self.geometry_classifier(torch.cat((average, latest), dim=1))
        return self.image_model(images) + geometry_logits


def predict_logits(model, inputs, device):
    return model(*(value.to(device) for value in inputs))


def build_model(num_classes, architecture="baseline"):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {architecture}")

    model = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(128 * 8 * 8, num_classes),
    )
    if architecture in ("residual", "geometry", "trajectory", "multiscale"):
        with torch.random.fork_rng(devices=[]):
            block = ResidualBlock(128, 32)
        model.insert(len(model) - 2, block)
    if architecture in ("geometry", "trajectory", "multiscale"):
        with torch.random.fork_rng(devices=[]):
            combined = GeometryCNN(model, num_classes, trajectory=architecture == "trajectory")
            if architecture == "multiscale":
                combined.image_model = MultiscaleImageCNN(model, num_classes)
        return combined
    return model
