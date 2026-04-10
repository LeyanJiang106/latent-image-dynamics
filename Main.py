import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def ensure_dir(path: os.PathLike) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)



def load_grayscale_image(path: os.PathLike, size: Tuple[int, int]) -> np.ndarray:
    """
    Load image as grayscale float32 array in [0, 1].
    size is (width, height) for PIL resize.
    """
    img = Image.open(path).convert("L")
    img = img.resize(size, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr



def save_tensor_image(tensor: torch.Tensor, path: os.PathLike) -> None:
    """
    Save tensor image of shape [1, H, W] or [H, W] in [0,1].
    """
    with torch.no_grad():
        if tensor.ndim == 3:
            tensor = tensor.squeeze(0)
        array = tensor.detach().cpu().clamp(0.0, 1.0).numpy()
        img = Image.fromarray((array * 255.0).astype(np.uint8))
        img.save(path)



def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """
    [H, W] -> [1, H, W]
    """
    return torch.from_numpy(image).unsqueeze(0)



def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """
    [1, H, W] or [H, W] -> [H, W]
    """
    if tensor.ndim == 3:
        tensor = tensor.squeeze(0)
    return tensor.detach().cpu().numpy()



def compute_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)



def compute_psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    mse = F.mse_loss(pred, target).item()
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((max_val ** 2) / mse)



def gaussian_window(window_size: int = 11, sigma: float = 1.5, device: str = "cpu") -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = torch.outer(g, g)
    return window_2d.unsqueeze(0).unsqueeze(0)



def compute_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> float:
    """
    Very standard grayscale SSIM approximation.
    Input tensors: [B,1,H,W], values in [0,1]
    """
    device = pred.device
    window = gaussian_window(window_size=window_size, sigma=1.5, device=device)

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu_x = F.conv2d(pred, window, padding=window_size // 2)
    mu_y = F.conv2d(target, window, padding=window_size // 2)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(pred * pred, window, padding=window_size // 2) - mu_x2
    sigma_y2 = F.conv2d(target * target, window, padding=window_size // 2) - mu_y2
    sigma_xy = F.conv2d(pred * target, window, padding=window_size // 2) - mu_xy

    numerator = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    ssim_map = numerator / (denominator + 1e-8)
    return float(ssim_map.mean().item())


# ------------------------------------------------------------
# Dataset: scan two endpoint images into matching patches
# ------------------------------------------------------------


class PairPatchDataset(Dataset):
    def __init__(
        self,
        image_t1: np.ndarray,
        image_t3: np.ndarray,
        patch_size: int = 64,
        stride: int = 16,
    ) -> None:
        super().__init__()
        if image_t1.shape != image_t3.shape:
            raise ValueError("image_t1 and image_t3 must have the same shape")

        self.patch_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        h, w = image_t1.shape

        for top in range(0, h - patch_size + 1, stride):
            for left in range(0, w - patch_size + 1, stride):
                p1 = image_t1[top : top + patch_size, left : left + patch_size]
                p3 = image_t3[top : top + patch_size, left : left + patch_size]
                self.patch_pairs.append((image_to_tensor(p1), image_to_tensor(p3)))

        if not self.patch_pairs:
            raise ValueError("No patches extracted. Check patch_size and stride.")

    def __len__(self) -> int:
        return len(self.patch_pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.patch_pairs[idx]


# ------------------------------------------------------------
# Model blocks
# ------------------------------------------------------------


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SimpleEncoder(nn.Module):
    """
    Keep spatial size the same.
    1-channel image -> 1-channel latent map.
    """

    def __init__(self, in_ch: int = 1, hidden: Sequence[int] = (16, 32, 32, 16), latent_ch: int = 1) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_ch
        for h in hidden:
            layers.append(nn.Conv2d(prev, h, kernel_size=3, padding=1))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            prev = h
        layers.append(nn.Conv2d(prev, latent_ch, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleDecoder(nn.Module):
    def __init__(self, latent_ch: int = 1, hidden: Sequence[int] = (16, 32, 32, 16), out_ch: int = 1) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev = latent_ch
        for h in hidden:
            layers.append(nn.Conv2d(prev, h, kernel_size=3, padding=1))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            prev = h
        layers.append(nn.Conv2d(prev, out_ch, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(z))


class UNetFieldNet(nn.Module):
    """
    Input: endpoint image t1 patch [B,1,H,W]
    Output: flow fields for each step [B, num_steps, 2, H, W]
    """

    def __init__(self, in_ch: int = 1, base: int = 16, num_steps: int = 4) -> None:
        super().__init__()
        self.num_steps = num_steps

        self.down1 = ConvBlock(in_ch, base)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = ConvBlock(base, base * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 2, base * 4)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv_up2 = ConvBlock(base * 4 + base * 2, base * 2)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv_up1 = ConvBlock(base * 2 + base, base)

        self.out = nn.Conv2d(base, num_steps * 2, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        b = self.bottleneck(self.pool2(d2))

        u2 = self.up2(b)
        u2 = torch.cat([u2, d2], dim=1)
        u2 = self.conv_up2(u2)

        u1 = self.up1(u2)
        u1 = torch.cat([u1, d1], dim=1)
        u1 = self.conv_up1(u1)

        flow = self.out(u1)
        B, _, H, W = flow.shape
        flow = flow.view(B, self.num_steps, 2, H, W)
        return flow


# ------------------------------------------------------------
# Advection in latent space using bilinear sampling
# ------------------------------------------------------------


class LatentAdvection(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, z: torch.Tensor, flow: torch.Tensor, dt: float) -> torch.Tensor:
        """
        z:    [B, 1, H, W]
        flow: [B, 2, H, W], where flow[:,0] = dx, flow[:,1] = dy

        We use backward warping:
            z(x, t+dt) = z(x - w(x,t) * dt, t)
        """
        B, C, H, W = z.shape
        if C != 1:
            raise ValueError("This prototype expects latent channel = 1.")

        device = z.device
        dtype = z.dtype

        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype),
            torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype),
            indexing="ij",
        )
        base_grid = torch.stack((xx, yy), dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)

        # Normalize flow from pixels to [-1,1] grid units.
        dx = flow[:, 0, :, :] * (2.0 / max(W - 1, 1))
        dy = flow[:, 1, :, :] * (2.0 / max(H - 1, 1))

        sample_grid = base_grid.clone()
        sample_grid[..., 0] = sample_grid[..., 0] - dt * dx
        sample_grid[..., 1] = sample_grid[..., 1] - dt * dy

        z_next = F.grid_sample(
            z,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return z_next


# ------------------------------------------------------------
# Full pipeline
# ------------------------------------------------------------


class LatentDynamicsModel(nn.Module):
    def __init__(self, num_steps: int = 4) -> None:
        super().__init__()
        self.num_steps = num_steps
        self.encoder = SimpleEncoder()
        self.decoder = SimpleDecoder()
        self.field_net = UNetFieldNet(num_steps=num_steps)
        self.advect = LatentAdvection()

    def evolve_latent(self, z0: torch.Tensor, flows: torch.Tensor, dt: float, steps: int | None = None) -> torch.Tensor:
        if steps is None:
            steps = self.num_steps
        z = z0
        for i in range(steps):
            z = self.advect(z, flows[:, i], dt)
        return z

    def forward(self, x1: torch.Tensor, dt: float, steps: int | None = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z0 = self.encoder(x1)
        flows = self.field_net(x1)
        zT = self.evolve_latent(z0, flows, dt=dt, steps=steps)
        xT = self.decoder(zT)
        return xT, z0, flows

    def predict_midpoint(self, x1: torch.Tensor, dt: float, midpoint_steps: int) -> torch.Tensor:
        z0 = self.encoder(x1)
        flows = self.field_net(x1)
        z_mid = self.evolve_latent(z0, flows, dt=dt, steps=midpoint_steps)
        x_mid = self.decoder(z_mid)
        return x_mid


# ------------------------------------------------------------
# Losses
# ------------------------------------------------------------


@dataclass
class LossWeights:
    lambda_ae: float = 0.2
    lambda_magnitude: float = 1e-4
    lambda_smooth: float = 1e-4



def compute_losses(
    model: LatentDynamicsModel,
    x1: torch.Tensor,
    x3: torch.Tensor,
    dt: float,
    weights: LossWeights,
) -> Tuple[torch.Tensor, dict]:
    x3_pred, z0, flows = model(x1, dt=dt, steps=model.num_steps)

    # Dynamics loss: endpoint reconstruction
    loss_dynamics = F.mse_loss(x3_pred, x3)

    # AE-style loss: reconstruct x1 from z0 and align latent target at x3
    x1_recon = model.decoder(z0)
    z3_from_x3 = model.encoder(x3)
    z3_evolved = model.evolve_latent(z0, flows, dt=dt, steps=model.num_steps)

    loss_ae = F.mse_loss(x1_recon, x1) + F.mse_loss(z3_evolved, z3_from_x3)

    # Magnitude regularization on flow
    loss_magnitude = (flows ** 2).mean()

    # Temporal smoothness across steps
    if model.num_steps > 1:
        loss_smooth = ((flows[:, 1:] - flows[:, :-1]) ** 2).mean()
    else:
        loss_smooth = torch.zeros((), device=x1.device, dtype=x1.dtype)

    total = (
        loss_dynamics
        + weights.lambda_ae * loss_ae
        + weights.lambda_magnitude * loss_magnitude
        + weights.lambda_smooth * loss_smooth
    )

    parts = {
        "total": float(total.item()),
        "dynamics": float(loss_dynamics.item()),
        "ae": float(loss_ae.item()),
        "magnitude": float(loss_magnitude.item()),
        "smooth": float(loss_smooth.item()),
    }
    return total, parts


# ------------------------------------------------------------
# Train / inference helpers
# ------------------------------------------------------------


@dataclass
class TrainConfig:
    image_size: int = 256
    patch_size: int = 64
    stride: int = 16
    batch_size: int = 16
    epochs: int = 50
    learning_rate: float = 1e-3
    num_steps: int = 4
    dt: float = 1.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    lambda_ae: float = 0.2
    lambda_magnitude: float = 1e-4
    lambda_smooth: float = 1e-4



def train_model(
    image_t1: np.ndarray,
    image_t3: np.ndarray,
    config: TrainConfig,
    save_dir: os.PathLike,
) -> LatentDynamicsModel:
    set_seed(config.seed)
    ensure_dir(save_dir)

    dataset = PairPatchDataset(
        image_t1=image_t1,
        image_t3=image_t3,
        patch_size=config.patch_size,
        stride=config.stride,
    )
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=0)

    model = LatentDynamicsModel(num_steps=config.num_steps).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    weights = LossWeights(
        lambda_ae=config.lambda_ae,
        lambda_magnitude=config.lambda_magnitude,
        lambda_smooth=config.lambda_smooth,
    )

    best_loss = float("inf")
    best_path = Path(save_dir) / "best_model.pt"

    for epoch in range(1, config.epochs + 1):
        model.train()
        running = {"total": 0.0, "dynamics": 0.0, "ae": 0.0, "magnitude": 0.0, "smooth": 0.0}
        num_batches = 0

        for x1, x3 in loader:
            x1 = x1.to(config.device)
            x3 = x3.to(config.device)

            optimizer.zero_grad()
            total_loss, parts = compute_losses(model, x1, x3, dt=config.dt, weights=weights)
            total_loss.backward()
            optimizer.step()

            for key in running:
                running[key] += parts[key]
            num_batches += 1

        for key in running:
            running[key] /= max(num_batches, 1)

        print(
            f"Epoch {epoch:03d} | "
            f"total={running['total']:.6f} "
            f"dyn={running['dynamics']:.6f} "
            f"ae={running['ae']:.6f} "
            f"mag={running['magnitude']:.6f} "
            f"smooth={running['smooth']:.6f}"
        )

        if running["total"] < best_loss:
            best_loss = running["total"]
            torch.save(model.state_dict(), best_path)

    print(f"Best model saved to: {best_path}")
    model.load_state_dict(torch.load(best_path, map_location=config.device))
    return model


@torch.no_grad()
def predict_full_image(model: LatentDynamicsModel, image: np.ndarray, device: str, dt: float, steps: int) -> torch.Tensor:
    model.eval()
    x = image_to_tensor(image).unsqueeze(0).to(device)  # [1,1,H,W]
    pred, _, _ = model(x, dt=dt, steps=steps)
    return pred.squeeze(0).cpu()


@torch.no_grad()
def predict_mid_image(model: LatentDynamicsModel, image: np.ndarray, device: str, dt: float, midpoint_steps: int) -> torch.Tensor:
    model.eval()
    x = image_to_tensor(image).unsqueeze(0).to(device)
    pred_mid = model.predict_midpoint(x, dt=dt, midpoint_steps=midpoint_steps)
    return pred_mid.squeeze(0).cpu()


@torch.no_grad()
def predict_sequence(model: LatentDynamicsModel, image: np.ndarray, device: str, dt: float) -> List[torch.Tensor]:
    model.eval()
    x = image_to_tensor(image).unsqueeze(0).to(device)
    z0 = model.encoder(x)
    flows = model.field_net(x)

    outputs: List[torch.Tensor] = []
    z = z0
    outputs.append(model.decoder(z).squeeze(0).cpu())
    for step in range(model.num_steps):
        z = model.advect(z, flows[:, step], dt)
        outputs.append(model.decoder(z).squeeze(0).cpu())
    return outputs


# ------------------------------------------------------------
# Main script
# ------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simplified latent image dynamics prototype")
    parser.add_argument("--t1", type=str, required=True, help="Path to image at time t1")
    parser.add_argument("--t2", type=str, required=True, help="Path to image at time t2 (validation)")
    parser.add_argument("--t3", type=str, required=True, help="Path to image at time t3")
    parser.add_argument("--output_dir", type=str, default="outputs")

    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--num_steps", type=int, default=4)
    parser.add_argument("--dt", type=float, default=1.0)

    parser.add_argument("--lambda_ae", type=float, default=0.2)
    parser.add_argument("--lambda_magnitude", type=float, default=1e-4)
    parser.add_argument("--lambda_smooth", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    config = TrainConfig(
        image_size=args.image_size,
        patch_size=args.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        num_steps=args.num_steps,
        dt=args.dt,
        seed=args.seed,
        lambda_ae=args.lambda_ae,
        lambda_magnitude=args.lambda_magnitude,
        lambda_smooth=args.lambda_smooth,
    )

    ensure_dir(args.output_dir)

    size = (config.image_size, config.image_size)
    image_t1 = load_grayscale_image(args.t1, size=size)
    image_t2 = load_grayscale_image(args.t2, size=size)
    image_t3 = load_grayscale_image(args.t3, size=size)

    print("Training on (t1, t3) patches...")
    model = train_model(image_t1, image_t3, config=config, save_dir=args.output_dir)

    print("Predicting full endpoint t3 from t1...")
    pred_t3 = predict_full_image(model, image_t1, device=config.device, dt=config.dt, steps=config.num_steps)
    save_tensor_image(pred_t3, Path(args.output_dir) / "pred_t3.png")

    midpoint_steps = max(1, config.num_steps // 2)
    print(f"Predicting midpoint t2 using {midpoint_steps} evolution steps...")
    pred_t2 = predict_mid_image(model, image_t1, device=config.device, dt=config.dt, midpoint_steps=midpoint_steps)
    save_tensor_image(pred_t2, Path(args.output_dir) / "pred_t2.png")

    target_t2 = image_to_tensor(image_t2).unsqueeze(0)
    pred_t2_b = pred_t2.unsqueeze(0)

    mse_t2 = compute_mse(pred_t2_b, target_t2).item()
    psnr_t2 = compute_psnr(pred_t2_b, target_t2)
    ssim_t2 = compute_ssim(pred_t2_b, target_t2)

    print("Validation against true t2:")
    print(f"  MSE :  {mse_t2:.6f}")
    print(f"  PSNR:  {psnr_t2:.4f}")
    print(f"  SSIM:  {ssim_t2:.4f}")

    with open(Path(args.output_dir) / "metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"MSE={mse_t2:.8f}\n")
        f.write(f"PSNR={psnr_t2:.8f}\n")
        f.write(f"SSIM={ssim_t2:.8f}\n")

    print("Saving whole decoded evolution sequence...")
    seq = predict_sequence(model, image_t1, device=config.device, dt=config.dt)
    seq_dir = Path(args.output_dir) / "sequence"
    ensure_dir(seq_dir)
    for i, frame in enumerate(seq):
        save_tensor_image(frame, seq_dir / f"frame_{i:02d}.png")

    print(f"Done. Outputs are in: {args.output_dir}")


if __name__ == "__main__":
    main()
