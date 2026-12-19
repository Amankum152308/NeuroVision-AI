from __future__ import annotations


def build_unet():
    try:
        from monai.networks.nets import UNet
    except ImportError as exc:
        raise RuntimeError(
            "Model training requires PyTorch and MONAI. Install backend/requirements-ml.txt first."
        ) from exc
    return UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    )
