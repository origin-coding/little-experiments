"""The fixed convolutional model for the primary experiment."""

from torch import Tensor, nn


class SmallCNN(nn.Module):
    """A fixed 421,642-parameter CNN for 1x28x28 Fashion-MNIST images."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Return unnormalized class logits for a batch of images."""

        return self.classifier(self.features(images))


def trainable_parameter_count(model: nn.Module) -> int:
    """Return the number of parameters updated during training."""

    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
