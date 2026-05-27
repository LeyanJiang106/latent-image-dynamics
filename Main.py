import argparse
import os
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Utility functions
# ============================================================

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_image(path, image_size=None):
    """
    Load image as grayscale tensor in range [-1, 1].
    Output shape: [1, H, W]
    """
    img = Image.open(path).convert("L")

    if image_size is not None:
        img = img.resize((image_size, image_size), Image.BILINEAR)

    arr = np.array(img).astype(np.float32) / 255.0
    arr = arr * 2.0 - 1.0

    tensor = torch.from_numpy(arr).unsqueeze(0)
    return tensor


def save_image(tensor, path):
    """
    Save tensor image.
    Accepts shape [1, H, W] or [H, W] or [B, 1, H, W].
    Tensor is assumed to be in [-1, 1].
    """
    if tensor.dim() == 4:
        tensor = tensor[0]
    if tensor.dim() == 3:
        tensor = tensor[0]

    tensor = tensor.detach().cpu().clamp(-1, 1)
    arr = ((tensor.numpy() + 1.0) / 2.0 * 255.0).astype(np.uint8)

    Image.fromarray(arr).save(path)


def mse_metric(pred, target):
    return torch.mean((pred - target) ** 2).item()


def mae_metric(pred, target):
    return torch.mean(torch.abs(pred - target)).item()


def psnr_metric(pred, target):
    """
    Images are in [-1, 1], so max range is 2.
    """
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0:
        return float("inf")
    return 20.0 * math.log10(2.0 / math.sqrt(mse))


def simple_ssim(pred, target):
    """
    Simple global SSIM approximation.
    Good enough for validation reporting.
    """
    pred = pred.detach().cpu()
    target = target.detach().cpu()

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu_x = pred.mean()
    mu_y = target.mean()

    sigma_x = pred.var()
    sigma_y = target.var()
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean()

    numerator = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)

    return (numerator / denominator).item()


# ============================================================
# Patch dataset
# ============================================================

class PairPatchDataset(Dataset):
    """
    Dataset of paired patches from t1 and t3.

    The professor's requirement:
    - train using t1 and t3
    - validate the estimated middle state against t2

    So this dataset only uses t1 and t3.
    """

    def __init__(self, image_t1, image_t3, patch_size=128, stride=32):
        super().__init__()

        self.image_t1 = image_t1
        self.image_t3 = image_t3
        self.patch_size = patch_size
        self.stride = stride

        _, H, W = image_t1.shape

        self.coords = []
        for y in range(0, H - patch_size + 1, stride):
            for x in range(0, W - patch_size + 1, stride):
                self.coords.append((y, x))

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, index):
        y, x = self.coords[index]
        p = self.patch_size

        patch_t1 = self.image_t1[:, y:y+p, x:x+p]
        patch_t3 = self.image_t3[:, y:y+p, x:x+p]

        return patch_t1, patch_t3


# ============================================================
# Neural network building blocks
# ============================================================

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()

        padding = kernel_size // 2

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class EncoderPhi(nn.Module):
    """
    phi: image space -> latent space

    This follows the paper's idea of using convolution-only encoding
    so that spatial correspondence is mostly preserved.
    """

    def __init__(self, in_channels=1, latent_channels=1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 64, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 32, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, latent_channels, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


class UNetSmall(nn.Module):
    """
    Small U-Net.

    Used for:
    - psi: latent -> image
    - eta: image -> advection vector fields
    """

    def __init__(self, in_channels, out_channels, base_channels=32, kernel_size=3):
        super().__init__()

        self.down1 = ConvBlock(in_channels, base_channels, kernel_size)
        self.down2 = ConvBlock(base_channels, base_channels * 2, kernel_size)
        self.down3 = ConvBlock(base_channels * 2, base_channels * 4, kernel_size)

        self.pool = nn.MaxPool2d(2)

        self.middle = ConvBlock(base_channels * 4, base_channels * 8, kernel_size)

        self.up3 = ConvBlock(base_channels * 8 + base_channels * 4, base_channels * 4, kernel_size)
        self.up2 = ConvBlock(base_channels * 4 + base_channels * 2, base_channels * 2, kernel_size)
        self.up1 = ConvBlock(base_channels * 2 + base_channels, base_channels, kernel_size)

        self.final = nn.Conv2d(base_channels, out_channels, 1)

    def forward(self, x):
        d1 = self.down1(x)
        x = self.pool(d1)

        d2 = self.down2(x)
        x = self.pool(d2)

        d3 = self.down3(x)
        x = self.pool(d3)

        x = self.middle(x)

        x = F.interpolate(x, size=d3.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, d3], dim=1)
        x = self.up3(x)

        x = F.interpolate(x, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, d2], dim=1)
        x = self.up2(x)

        x = F.interpolate(x, size=d1.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, d1], dim=1)
        x = self.up1(x)

        return self.final(x)


# ============================================================
# Latent advection
# ============================================================

def make_base_grid(batch_size, height, width, device):
    """
    Create normalized grid for torch.grid_sample.

    Output shape: [B, H, W, 2]
    Coordinates are in [-1, 1].
    """
    ys = torch.linspace(-1.0, 1.0, height, device=device)
    xs = torch.linspace(-1.0, 1.0, width, device=device)

    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=-1)
    grid = grid.unsqueeze(0).repeat(batch_size, 1, 1, 1)

    return grid


def advect_latent(z, field, dt=1.0):
    """
    One semi-Lagrangian advection step.

    Paper idea:
        z(x, t + dt) = z(x - w(x,t) dt, t)

    z shape:     [B, 1, H, W]
    field shape: [B, 2, H, W]

    field[:, 0] is x-direction velocity
    field[:, 1] is y-direction velocity
    """
    B, C, H, W = z.shape
    device = z.device

    base_grid = make_base_grid(B, H, W, device)

    # Normalize vector field to grid_sample coordinate scale.
    # The tanh keeps motion stable.
    field = torch.tanh(field)

    vx = field[:, 0]
    vy = field[:, 1]

    # Convert pixel-like displacement into normalized coordinate displacement.
    # This scaling is intentionally conservative.
    dx = vx * dt * (2.0 / max(W - 1, 1))
    dy = vy * dt * (2.0 / max(H - 1, 1))

    displacement = torch.stack([dx, dy], dim=-1)

    # backward tracing: x - w dt
    sample_grid = base_grid - displacement

    z_next = F.grid_sample(
        z,
        sample_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )

    return z_next


# ============================================================
# Main model: Phi_t = psi o P_t o (phi, eta)
# ============================================================

class LatentDynamicsModel(nn.Module):
    def __init__(self, steps=2):
        super().__init__()

        self.steps = steps

        self.phi = EncoderPhi(in_channels=1, latent_channels=1)

        self.psi = UNetSmall(
            in_channels=1,
            out_channels=1,
            base_channels=32,
            kernel_size=3,
        )

        # eta predicts one 2D vector field for each evolution step.
        self.eta = UNetSmall(
            in_channels=1,
            out_channels=steps * 2,
            base_channels=32,
            kernel_size=5,
        )

    def forward(self, x):
        """
        Input:
            x = image at t1

        Output:
            decoded_frames: list of decoded images
                decoded_frames[0] is reconstruction of t1
                decoded_frames[1] is estimated midpoint if steps=2
                decoded_frames[2] is estimated final t3 if steps=2

            latent_frames: list of latent variables
            fields: vector fields of shape [B, steps, 2, H, W]
        """
        B, C, H, W = x.shape

        z = self.phi(x)

        raw_fields = self.eta(x)
        fields = raw_fields.view(B, self.steps, 2, H, W)

        latent_frames = [z]
        decoded_frames = [self.psi(z)]

        current_z = z

        for step in range(self.steps):
            current_field = fields[:, step]
            current_z = advect_latent(current_z, current_field, dt=1.0)

            latent_frames.append(current_z)
            decoded_frames.append(self.psi(current_z))

        return decoded_frames, latent_frames, fields


# ============================================================
# Loss function
# ============================================================

def compute_loss(
    model,
    x_t1,
    x_t3,
    lambda_ae=1.0,
    lambda_magnitude=0.001,
    lambda_smooth=0.01,
):
    """
    Loss follows the paper's structure:

    1. dynamics loss:
       decoded final latent state should match t3

    2. autoencoder / latent consistency loss:
       t1 should reconstruct itself;
       evolved final latent should be close to phi(t3)

    3. vector field magnitude regularization

    4. temporal smoothness regularization
    """

    decoded_frames, latent_frames, fields = model(x_t1)

    x_recon_t1 = decoded_frames[0]
    x_pred_t3 = decoded_frames[-1]

    z_pred_t3 = latent_frames[-1]
    z_true_t3 = model.phi(x_t3)

    # Main endpoint loss: train t1 -> t3.
    loss_dynamics = F.mse_loss(x_pred_t3, x_t3)

    # Autoencoder and latent consistency.
    loss_ae_image = F.mse_loss(x_recon_t1, x_t1)
    loss_ae_latent = F.mse_loss(z_pred_t3, z_true_t3.detach())
    loss_ae = loss_ae_image + loss_ae_latent

    # Keep vector fields from becoming too large.
    loss_magnitude = torch.mean(fields ** 2)

    # Smoothness across time.
    if fields.shape[1] > 1:
        loss_smooth = torch.mean((fields[:, 1:] - fields[:, :-1]) ** 2)
    else:
        loss_smooth = torch.tensor(0.0, device=x_t1.device)

    total_loss = (
        loss_dynamics
        + lambda_ae * loss_ae
        + lambda_magnitude * loss_magnitude
        + lambda_smooth * loss_smooth
    )

    loss_dict = {
        "total": total_loss.item(),
        "dynamics": loss_dynamics.item(),
        "ae": loss_ae.item(),
        "magnitude": loss_magnitude.item(),
        "smooth": loss_smooth.item(),
    }

    return total_loss, loss_dict


# ============================================================
# Full-image inference by patch stitching
# ============================================================

@torch.no_grad()
def predict_full_image(model, image_t1, patch_size=128, stride=64, device="cpu"):
    """
    Predict full sequence by running model on patches and averaging overlaps.

    Returns:
        frames: list of tensors [1, H, W]
    """
    model.eval()

    image_t1 = image_t1.to(device)
    _, H, W = image_t1.shape

    steps = model.steps
    num_frames = steps + 1

    outputs = [
        torch.zeros(1, H, W, device=device)
        for _ in range(num_frames)
    ]

    counts = [
        torch.zeros(1, H, W, device=device)
        for _ in range(num_frames)
    ]

    coords = []
    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            coords.append((y, x))

    # Ensure last row and last column are covered.
    ys = list(range(0, H - patch_size + 1, stride))
    xs = list(range(0, W - patch_size + 1, stride))

    if ys[-1] != H - patch_size:
        ys.append(H - patch_size)
    if xs[-1] != W - patch_size:
        xs.append(W - patch_size)

    coords = [(y, x) for y in ys for x in xs]

    for y, x in coords:
        patch = image_t1[:, y:y+patch_size, x:x+patch_size].unsqueeze(0)

        decoded_frames, _, _ = model(patch)

        for k, frame in enumerate(decoded_frames):
            frame = frame.squeeze(0)
            outputs[k][:, y:y+patch_size, x:x+patch_size] += frame
            counts[k][:, y:y+patch_size, x:x+patch_size] += 1.0

    frames = []
    for k in range(num_frames):
        frames.append(outputs[k] / counts[k].clamp_min(1.0))

    return frames


# ============================================================
# Training
# ============================================================

def train(args):
    set_seed(args.seed)

    os.makedirs(args.out, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Using device: {device}")

    print("Loading images...")
    image_t1 = load_image(args.t1, image_size=args.image_size)
    image_t2 = load_image(args.t2, image_size=args.image_size)
    image_t3 = load_image(args.t3, image_size=args.image_size)

    print(f"Image shape: {image_t1.shape}")

    dataset = PairPatchDataset(
        image_t1=image_t1,
        image_t3=image_t3,
        patch_size=args.patch_size,
        stride=args.stride,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    print(f"Number of training patches: {len(dataset)}")

    model = LatentDynamicsModel(steps=args.steps).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
    )

    log_path = os.path.join(args.out, "training_log.txt")

    print("Start training...")
    with open(log_path, "w") as f:
        f.write("epoch,total,dynamics,ae,magnitude,smooth\n")

    for epoch in range(1, args.epochs + 1):
        model.train()

        epoch_losses = {
            "total": 0.0,
            "dynamics": 0.0,
            "ae": 0.0,
            "magnitude": 0.0,
            "smooth": 0.0,
        }

        for x_t1, x_t3 in loader:
            x_t1 = x_t1.to(device)
            x_t3 = x_t3.to(device)

            optimizer.zero_grad()

            loss, loss_dict = compute_loss(
                model,
                x_t1,
                x_t3,
                lambda_ae=args.lambda_ae,
                lambda_magnitude=args.lambda_magnitude,
                lambda_smooth=args.lambda_smooth,
            )

            loss.backward()
            optimizer.step()

            for key in epoch_losses:
                epoch_losses[key] += loss_dict[key]

        for key in epoch_losses:
            epoch_losses[key] /= len(loader)

        if epoch % args.print_every == 0 or epoch == 1:
            print(
                f"Epoch {epoch:04d} | "
                f"total={epoch_losses['total']:.6f} | "
                f"dyn={epoch_losses['dynamics']:.6f} | "
                f"ae={epoch_losses['ae']:.6f} | "
                f"mag={epoch_losses['magnitude']:.6f} | "
                f"smooth={epoch_losses['smooth']:.6f}"
            )

        with open(log_path, "a") as f:
            f.write(
                f"{epoch},"
                f"{epoch_losses['total']},"
                f"{epoch_losses['dynamics']},"
                f"{epoch_losses['ae']},"
                f"{epoch_losses['magnitude']},"
                f"{epoch_losses['smooth']}\n"
            )

    print("Training finished.")

    checkpoint_path = os.path.join(args.out, "checkpoint.pt")
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")

    print("Running full-image inference...")

    frames = predict_full_image(
        model=model,
        image_t1=image_t1,
        patch_size=args.patch_size,
        stride=args.infer_stride,
        device=device,
    )

    for i, frame in enumerate(frames):
        save_image(frame, os.path.join(args.out, f"frame_{i:02d}.png"))

    # If steps=2:
    # frame_00 = t1 reconstruction
    # frame_01 = predicted t2 / midpoint
    # frame_02 = predicted t3
    midpoint_index = args.steps // 2

    predicted_midpoint = frames[midpoint_index].cpu()
    predicted_final = frames[-1].cpu()

    save_image(predicted_midpoint, os.path.join(args.out, "prediction_midpoint.png"))
    save_image(predicted_final, os.path.join(args.out, "prediction_final.png"))
    save_image(image_t2, os.path.join(args.out, "ground_truth_t2.png"))
    save_image(image_t3, os.path.join(args.out, "ground_truth_t3.png"))

    print("Computing validation metrics...")

    metrics = {}

    metrics["midpoint_mse_vs_t2"] = mse_metric(predicted_midpoint, image_t2)
    metrics["midpoint_mae_vs_t2"] = mae_metric(predicted_midpoint, image_t2)
    metrics["midpoint_psnr_vs_t2"] = psnr_metric(predicted_midpoint, image_t2)
    metrics["midpoint_ssim_vs_t2"] = simple_ssim(predicted_midpoint, image_t2)

    metrics["final_mse_vs_t3"] = mse_metric(predicted_final, image_t3)
    metrics["final_mae_vs_t3"] = mae_metric(predicted_final, image_t3)
    metrics["final_psnr_vs_t3"] = psnr_metric(predicted_final, image_t3)
    metrics["final_ssim_vs_t3"] = simple_ssim(predicted_final, image_t3)

    metrics_path = os.path.join(args.out, "metrics.txt")
    with open(metrics_path, "w") as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")

    print("Metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print(f"Saved outputs to: {args.out}")


# ============================================================
# Argument parser
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--t1", type=str, required=True, help="Path to first image.")
    parser.add_argument("--t2", type=str, required=True, help="Path to middle validation image.")
    parser.add_argument("--t3", type=str, required=True, help="Path to final image.")

    parser.add_argument("--out", type=str, default="outputs", help="Output folder.")

    parser.add_argument("--image-size", type=int, default=256,
                        help="Resize images to this square size. Use 256 for quick testing.")

    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--infer-stride", type=int, default=64)

    parser.add_argument("--steps", type=int, default=2,
                        help="Number of latent evolution steps. Use 2 for t1 -> t2 -> t3.")

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)

    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument("--lambda-ae", type=float, default=1.0)
    parser.add_argument("--lambda-magnitude", type=float, default=0.001)
    parser.add_argument("--lambda-smooth", type=float, default=0.01)

    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--cpu", action="store_true", help="Force CPU training.")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)