from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from nano_cond_gan import ConditionalDiscriminator, ConditionalGenerator


@dataclass
class TrainConfig:
    data_dir: Path = Path("data")
    out_dir: Path = Path("outputs/test")
    checkpoint: Path = Path("checkpoints/nano_cgan_mnist.pt")
    device: str = "auto"
    seed: int = 42
    epochs: int = 20
    batch_size: int = 128
    z_dim: int = 64
    label_dim: int = 16
    base_channels: int = 64
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    sample_every: int = 100
    sample_rows: int = 1
    max_steps: int = 0
    num_workers: int = 2
    amp: bool = False


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a nano 2D conditional GAN on MNIST.")
    parser.add_argument("--data-dir", type=Path, default=TrainConfig.data_dir)
    parser.add_argument("--out-dir", type=Path, default=TrainConfig.out_dir)
    parser.add_argument("--checkpoint", type=Path, default=TrainConfig.checkpoint)
    parser.add_argument("--device", default=TrainConfig.device)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--z-dim", type=int, default=TrainConfig.z_dim)
    parser.add_argument("--label-dim", type=int, default=TrainConfig.label_dim)
    parser.add_argument("--base-channels", type=int, default=TrainConfig.base_channels)
    parser.add_argument("--lr-g", type=float, default=TrainConfig.lr_g)
    parser.add_argument("--lr-d", type=float, default=TrainConfig.lr_d)
    parser.add_argument("--sample-every", type=int, default=TrainConfig.sample_every)
    parser.add_argument("--sample-rows", type=int, default=TrainConfig.sample_rows)
    parser.add_argument("--max-steps", type=int, default=TrainConfig.max_steps, help="0 means no step limit.")
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    return TrainConfig(**vars(args))


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_loader(config: TrainConfig) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # [1, 28, 28], range [0, 1]
            transforms.Normalize((0.5,), (0.5,)),  # [1, 28, 28], range roughly [-1, 1]
        ]
    )
    dataset = datasets.MNIST(
        root=str(config.data_dir),
        train=True,
        transform=transform,
        download=True,
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def make_fixed_grid_inputs(
    rows: int,
    z_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """创建训练过程中用于观察效果的固定采样输入。

    rows=1:
        labels: [0,1,2,3,4,5,6,7,8,9]
        z:      [10, z_dim]

    rows=10:
        labels: [0..9] 重复 10 次
        z:      [100, z_dim]
    """

    if rows < 1:
        raise ValueError("--sample-rows must be >= 1")

    labels = torch.arange(10, device=device).repeat(rows)  # [rows*10]
    z = torch.randn(rows * 10, z_dim, device=device)  # [rows*10, z_dim]
    return z, labels


@torch.no_grad()
def save_fixed_grid(
    generator: ConditionalGenerator,
    fixed_z: torch.Tensor,
    fixed_labels: torch.Tensor,
    out_path: Path,
) -> None:
    generator.eval()
    fake = generator(fixed_z, fixed_labels)
    # fake: [-1, 1] -> [0, 1]
    fake = (fake + 1.0) * 0.5
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(fake.cpu(), out_path, nrow=10)
    generator.train()


def save_checkpoint(
    config: TrainConfig,
    generator: ConditionalGenerator,
    discriminator: ConditionalDiscriminator,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    step: int,
) -> None:
    config.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
            "step": step,
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
        },
        config.checkpoint,
    )


def main() -> None:
    config = parse_args()
    torch.manual_seed(config.seed)
    device = pick_device(config.device)

    loader = make_loader(config)
    generator = ConditionalGenerator(
        z_dim=config.z_dim,
        num_classes=10,
        label_dim=config.label_dim,
        base_channels=config.base_channels,
    ).to(device)
    discriminator = ConditionalDiscriminator(
        num_classes=10,
        label_dim=config.label_dim,
        base_channels=config.base_channels,
    ).to(device)

    opt_g = torch.optim.Adam(generator.parameters(), lr=config.lr_g, betas=(config.beta1, config.beta2))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=config.lr_d, betas=(config.beta1, config.beta2))
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and device.type == "cuda")

    fixed_z, fixed_labels = make_fixed_grid_inputs(
        rows=config.sample_rows,
        z_dim=config.z_dim,
        device=device,
    )

    print(f"device: {device}")
    print(f"generator params: {sum(p.numel() for p in generator.parameters() if p.requires_grad):,}")
    print(f"discriminator params: {sum(p.numel() for p in discriminator.parameters() if p.requires_grad):,}")

    step = 0
    for epoch in range(1, config.epochs + 1):
        for real_images, labels in loader:
            step += 1
            real_images = real_images.to(device, non_blocking=True)  # [B, 1, 28, 28]
            labels = labels.to(device, non_blocking=True)  # [B]
            batch = real_images.shape[0]

            real_targets = torch.ones(batch, device=device)
            fake_targets = torch.zeros(batch, device=device)

            # -------------------------
            # 1. 更新判别器 D
            # -------------------------
            z = torch.randn(batch, config.z_dim, device=device)  # [B, z_dim]
            with torch.no_grad():
                fake_images = generator(z, labels)  # [B, 1, 28, 28]

            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=config.amp and device.type == "cuda"):
                real_logits = discriminator(real_images, labels)  # [B]
                fake_logits = discriminator(fake_images, labels)  # [B]
                loss_d_real = bce(real_logits, real_targets)
                loss_d_fake = bce(fake_logits, fake_targets)
                loss_d = loss_d_real + loss_d_fake

            scaler.scale(loss_d).backward()
            scaler.step(opt_d)

            # -------------------------
            # 2. 更新生成器 G
            # -------------------------
            z = torch.randn(batch, config.z_dim, device=device)  # [B, z_dim]
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=config.amp and device.type == "cuda"):
                fake_images = generator(z, labels)  # [B, 1, 28, 28]
                fake_logits_for_g = discriminator(fake_images, labels)  # [B]

                # non-saturating GAN loss:
                # 生成器希望 D(fake, label) 输出 real。
                loss_g = bce(fake_logits_for_g, real_targets)

            scaler.scale(loss_g).backward()
            scaler.step(opt_g)
            scaler.update()

            if step == 1 or step % 50 == 0:
                print(
                    f"epoch {epoch:02d} step {step:05d} "
                    f"| loss_d {loss_d.item():.4f} "
                    f"| loss_g {loss_g.item():.4f} "
                    f"| D(real) {real_logits.sigmoid().mean().item():.3f} "
                    f"| D(fake) {fake_logits.sigmoid().mean().item():.3f}"
                )

            if step == 1 or step % config.sample_every == 0:
                save_fixed_grid(generator, fixed_z, fixed_labels, config.out_dir / f"samples_step_{step:06d}.png")
                save_checkpoint(config, generator, discriminator, opt_g, opt_d, step)

            if config.max_steps > 0 and step >= config.max_steps:
                break

        if config.max_steps > 0 and step >= config.max_steps:
            break

    save_fixed_grid(generator, fixed_z, fixed_labels, config.out_dir / "samples_final.png")
    save_checkpoint(config, generator, discriminator, opt_g, opt_d, step)
    print(f"saved final samples: {config.out_dir / 'samples_final.png'}")
    print(f"saved checkpoint: {config.checkpoint}")


if __name__ == "__main__":
    main()
