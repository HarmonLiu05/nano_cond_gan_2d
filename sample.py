from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from nano_cond_gan import ConditionalGenerator


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample from a trained nano conditional GAN.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/nano_cgan_mnist.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/sample_digits.png"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--rows", type=int, default=10)
    args = parser.parse_args()

    device = pick_device(args.device)
    torch.manual_seed(args.seed)

    payload = torch.load(args.checkpoint, map_location=device)
    cfg = payload["config"]
    generator = ConditionalGenerator(
        z_dim=int(cfg["z_dim"]),
        num_classes=10,
        label_dim=int(cfg["label_dim"]),
        base_channels=int(cfg["base_channels"]),
    ).to(device)
    generator.load_state_dict(payload["generator"])
    generator.eval()

    # labels: [rows*10]，每一行都是 0-9
    labels = torch.arange(10, device=device).repeat(args.rows)

    # z: [rows*10, z_dim]
    z = torch.randn(args.rows * 10, int(cfg["z_dim"]), device=device)

    with torch.no_grad():
        fake = generator(z, labels)  # [rows*10, 1, 28, 28]
        fake = (fake + 1.0) * 0.5

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_image(fake.cpu(), args.out, nrow=10)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
