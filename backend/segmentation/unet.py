"""
2D U-Net architecture for medical image segmentation.
Encoder-decoder with skip connections, designed for BraTS multi-modal MRI input.
"""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two 3x3 convolutions each followed by BatchNorm and ReLU."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    Standard 2D U-Net for medical image segmentation.

    Default config for BraTS:
      - in_channels=4  (T1, T1ce, T2, FLAIR)
      - out_channels=4 (background, NCR, ED, ET)
      - encoder features: [64, 128, 256, 512]
      - bottleneck: 1024

    Architecture:
      Input -> [Enc64 -> Pool] -> [Enc128 -> Pool] -> [Enc256 -> Pool] -> [Enc512 -> Pool]
            -> Bottleneck1024
            -> [Up512 + Skip512 -> Dec512] -> [Up256 + Skip256 -> Dec256]
            -> [Up128 + Skip128 -> Dec128] -> [Up64 + Skip64 -> Dec64]
            -> 1x1 Conv -> Output
    """

    def __init__(self, in_channels=4, out_channels=4, features=None):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        self.encoder_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encoder_blocks.append(ConvBlock(ch, f))
            self.pools.append(nn.MaxPool2d(2, 2))
            ch = f

        bottleneck_ch = features[-1] * 2
        self.bottleneck = ConvBlock(features[-1], bottleneck_ch)

        self.upconvs = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        ch = bottleneck_ch
        for f in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(ch, f, kernel_size=2, stride=2))
            self.decoder_blocks.append(ConvBlock(f * 2, f))
            ch = f

        self.final_conv = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for enc, pool in zip(self.encoder_blocks, self.pools):
            x = enc(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        for upconv, dec, skip in zip(self.upconvs, self.decoder_blocks, reversed(skips)):
            x = upconv(x)
            if x.shape != skip.shape:
                x = nn.functional.interpolate(
                    x, size=skip.shape[2:], mode="bilinear", align_corners=True
                )
            x = torch.cat([skip, x], dim=1)
            x = dec(x)

        return self.final_conv(x)


def build_model(in_channels=4, out_channels=4, device="cpu"):
    from backend.config import UNET_BASE_FEATURES
    f = UNET_BASE_FEATURES
    features = [f, f*2, f*4, f*8]
    model = UNet(in_channels=in_channels, out_channels=out_channels, features=features)
    return model.to(device)