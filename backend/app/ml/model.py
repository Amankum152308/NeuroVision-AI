from __future__ import annotations


def build_unet(base_channels: int = 8, num_classes: int = 2):
    try:
        import torch
        from torch import nn
        from torch.nn import functional as functional
    except ImportError as exc:
        raise RuntimeError(
            "Model training requires PyTorch. Install backend/requirements-ml.txt first."
        ) from exc

    if base_channels < 2 or num_classes < 2:
        raise ValueError("The 3D U-Net requires at least two channels and classes.")

    def group_count(channels: int) -> int:
        return next(groups for groups in range(min(8, channels), 0, -1) if channels % groups == 0)

    def block(input_channels: int, output_channels: int):
        return nn.Sequential(
            nn.Conv3d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(group_count(output_channels), output_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(group_count(output_channels), output_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    class UNet3D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_channels = base_channels
            self.num_classes = num_classes
            self.encoder0 = block(1, base_channels)
            self.encoder1 = block(base_channels, base_channels * 2)
            self.encoder2 = block(base_channels * 2, base_channels * 4)
            self.bottleneck = block(base_channels * 4, base_channels * 8)
            self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
            self.up2 = nn.ConvTranspose3d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
            self.decoder2 = block(base_channels * 8, base_channels * 4)
            self.up1 = nn.ConvTranspose3d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
            self.decoder1 = block(base_channels * 4, base_channels * 2)
            self.up0 = nn.ConvTranspose3d(base_channels * 2, base_channels, kernel_size=2, stride=2)
            self.decoder0 = block(base_channels * 2, base_channels)
            self.output = nn.Conv3d(base_channels, num_classes, kernel_size=1)

        def forward(self, image):
            original_shape = image.shape[2:]
            padding = [(-size) % 8 for size in original_shape]
            if any(padding):
                image = functional.pad(
                    image,
                    (0, padding[2], 0, padding[1], 0, padding[0]),
                )

            first = self.encoder0(image)
            second = self.encoder1(self.pool(first))
            third = self.encoder2(self.pool(second))
            center = self.bottleneck(self.pool(third))
            decoded = self.decoder2(torch.cat((self.up2(center), third), dim=1))
            decoded = self.decoder1(torch.cat((self.up1(decoded), second), dim=1))
            decoded = self.decoder0(torch.cat((self.up0(decoded), first), dim=1))
            logits = self.output(decoded)
            return logits[
                :,
                :,
                :original_shape[0],
                :original_shape[1],
                :original_shape[2],
            ]

    return UNet3D()
