from __future__ import annotations

import torch
import torch.nn as nn


def weights_init_dcgan(module: nn.Module) -> None:
    """DCGAN 常用初始化。

    Conv / Linear:
        weight ~ N(0, 0.02)
    BatchNorm:
        weight ~ N(1, 0.02), bias = 0
    """

    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, mean=1.0, std=0.02)
        nn.init.zeros_(module.bias)


class ConditionalGenerator(nn.Module):
    """最小 2D conditional GAN 生成器。

    任务:
        z + label -> image

    这里的 condition 是 MNIST 数字类别 label，范围 0-9。

    核心做法:
        1. label -> embedding
        2. concat(z, label_embedding)
        3. Linear 投影成小 feature map
        4. ConvTranspose2d 逐步上采样到 28x28

    输入:
        z:      [B, z_dim]
        labels: [B]

    输出:
        image:  [B, 1, 28, 28], 数值范围 [-1, 1]
    """

    def __init__(
        self,
        z_dim: int = 64,
        num_classes: int = 10,
        label_dim: int = 16,
        base_channels: int = 64,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.num_classes = num_classes
        self.label_dim = label_dim
        self.base_channels = base_channels

        self.label_embedding = nn.Embedding(num_classes, label_dim)

        # concat 后形状:
        #   z:          [B, z_dim]
        #   label_emb:  [B, label_dim]
        #   condition:  [B, z_dim + label_dim]
        self.project = nn.Sequential(
            nn.Linear(z_dim + label_dim, base_channels * 4 * 7 * 7),
            nn.BatchNorm1d(base_channels * 4 * 7 * 7),
            nn.ReLU(inplace=True),
        )

        # 输入 reshape 后:
        #   [B, base_channels*4, 7, 7]
        #
        # 上采样路径:
        #   [B, C*4, 7, 7]
        #   -> [B, C*2, 14, 14]
        #   -> [B, C,   28, 28]
        #   -> [B, 1,   28, 28]
        self.net = nn.Sequential(
            nn.ConvTranspose2d(
                base_channels * 4,
                base_channels * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                base_channels * 2,
                base_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

        self.apply(weights_init_dcgan)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # z: [B, z_dim]
        batch = z.shape[0]

        # label_emb: [B, label_dim]
        label_emb = self.label_embedding(labels)

        # x: [B, z_dim + label_dim]
        x = torch.cat([z, label_emb], dim=1)

        # x: [B, base_channels*4*7*7]
        x = self.project(x)

        # x: [B, base_channels*4, 7, 7]
        x = x.view(batch, self.base_channels * 4, 7, 7)

        # image: [B, 1, 28, 28]
        return self.net(x)


class ConditionalDiscriminator(nn.Module):
    """最小 2D conditional GAN 判别器。

    任务:
        D(image, label) -> real/fake logit

    核心做法:
        1. label -> embedding
        2. embedding 经过 Linear 变成一张 label map: [B, 1, 28, 28]
        3. concat(image, label_map) 得到 [B, 2, 28, 28]
        4. CNN 输出一个 logit

    输入:
        image:  [B, 1, 28, 28]
        labels: [B]

    输出:
        logits: [B]

    注意:
        输出是 raw logits，不做 sigmoid。
        训练时用 BCEWithLogitsLoss，它内部会做稳定的 sigmoid + BCE。
    """

    def __init__(
        self,
        num_classes: int = 10,
        label_dim: int = 16,
        base_channels: int = 64,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.label_dim = label_dim
        self.base_channels = base_channels

        self.label_embedding = nn.Embedding(num_classes, label_dim)

        # label_emb: [B, label_dim]
        # label_map_flat: [B, 28*28]
        # label_map: [B, 1, 28, 28]
        self.label_to_map = nn.Sequential(
            nn.Linear(label_dim, 28 * 28),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # concat 输入:
        #   image:     [B, 1, 28, 28]
        #   label_map: [B, 1, 28, 28]
        #   x:         [B, 2, 28, 28]
        #
        # 下采样路径:
        #   [B, 2,   28, 28]
        #   -> [B, C,   14, 14]
        #   -> [B, C*2, 7, 7]
        #   -> flatten [B, C*2*7*7]
        #   -> logit [B, 1]
        self.features = nn.Sequential(
            nn.Conv2d(2, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Linear(base_channels * 2 * 7 * 7, 1)

        self.apply(weights_init_dcgan)

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # images: [B, 1, 28, 28]
        batch = images.shape[0]

        # label_emb: [B, label_dim]
        label_emb = self.label_embedding(labels)

        # label_map: [B, 1, 28, 28]
        label_map = self.label_to_map(label_emb).view(batch, 1, 28, 28)

        # x: [B, 2, 28, 28]
        x = torch.cat([images, label_map], dim=1)

        # x: [B, base_channels*2, 7, 7]
        x = self.features(x)

        # x: [B, base_channels*2*7*7]
        x = x.view(batch, -1)

        # logits: [B]
        return self.classifier(x).squeeze(1)
