#!/usr/bin/env python3
import os, sys, glob, time, math, random, argparse, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils as vutils
from PIL import Image

# =============== Optional NIfTI support ===============
try:
    import nibabel as nib
    HAVE_NIB = True
except Exception:
    HAVE_NIB = False

# =============== Optional UMAP for manifold ===============
try:
    import umap
    HAVE_UMAP = True
except Exception:
    HAVE_UMAP = False

from sklearn.manifold import TSNE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------
# Data
# --------------------------
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
NII_EXT = {".nii", ".nii.gz"}

def _is_img(p: Path): return p.suffix.lower() in IMG_EXT
def _is_nii(p: Path): return (p.suffix.lower() in NII_EXT) or (p.name.lower().endswith(".nii.gz"))

class OasisMR(Dataset):
    """
    Loads 2D MR slices from:
      - a directory tree of PNG/JPG *or*
      - NIfTI volumes (.nii/.nii.gz) -> takes central slice (or random) from axial plane.

    We assume "preprocessed" means intensities are roughly comparable; we still min-max to [0,1].
    """
    def __init__(self, root, image_size=128, center_slice=True, random_slice=False):
        self.root = Path(root)
        all_files = sorted([p for p in self.root.rglob("*") if p.is_file()])
        self.paths = [p for p in all_files if _is_img(p) or _is_nii(p)]
        if len(self.paths) == 0:
            raise FileNotFoundError(f"No images or NIfTI found under: {self.root}")
        assert not (center_slice and random_slice), "Use either center_slice or random_slice, not both."

        self.image_size = image_size
        self.center_slice = center_slice
        self.random_slice = random_slice

        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),                         # [0,1], CxHxW (C=1 for grayscale)
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.Normalize(mean=[0.5], std=[0.5])   # -> [-1,1]
        ])

    def __len__(self): return len(self.paths)

    def _load_nii_slice(self, p: Path):
        if not HAVE_NIB:
            raise RuntimeError(f"nibabel not installed but NIfTI file found: {p}")
        vol = nib.load(str(p)).get_fdata()  # float64, shape (X,Y,Z)
        vol = np.asarray(vol)
        # Normalize volume per-file robustly
        vmin, vmax = np.percentile(vol, 1), np.percentile(vol, 99)
        vol = np.clip((vol - vmin) / (vmax - vmin + 1e-6), 0, 1)
        zdim = vol.shape[-1]
        if self.center_slice:
            z = zdim // 2
        elif self.random_slice:
            z = np.random.randint(max(1, zdim // 4), min(zdim, 3*zdim//4))
        else:
            z = zdim // 2
        sl = vol[..., z]  # 2D slice
        return (sl * 255.0).astype(np.uint8)

    def _load_image(self, p: Path):
        im = Image.open(p)
        if im.mode != "L":
            im = im.convert("L")    # grayscale
        return im

    def __getitem__(self, idx):
        p = self.paths[idx]
        if _is_img(p):
            im = self._load_image(p)
        else:
            # NIfTI -> PIL Image from central (or random) slice
            sl = self._load_nii_slice(p)
            im = Image.fromarray(sl, mode="L")
        # tensor in [-1,1], shape (1,H,W)
        x = self.to_tensor(im)
        return x

# --------------------------
# VAE
# --------------------------
class Encoder(nn.Module):
    def __init__(self, z_dim=16):
        super().__init__()
        # 1 x 128 x 128 -> channels 32/64/128/256 with strides
        self.net = nn.Sequential(
            nn.Conv2d(1,   32, 4, 2, 1, bias=False), nn.BatchNorm2d(32),  nn.ReLU(True),  # 64x64
            nn.Conv2d(32,  64, 4, 2, 1, bias=False), nn.BatchNorm2d(64),  nn.ReLU(True),  # 32x32
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),  # 16x16
            nn.Conv2d(128,256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),  # 8x8
            nn.Conv2d(256,512, 4, 2, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(True),  # 4x4
            nn.Conv2d(512,512, 4, 2, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(True),  # 2x2
        )
        self.flatten = nn.Flatten()
        self.fc_mu  = nn.Linear(512*2*2, z_dim)
        self.fc_logvar = nn.Linear(512*2*2, z_dim)

    def forward(self, x):
        h = self.net(x)
        h = self.flatten(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

class Decoder(nn.Module):
    def __init__(self, z_dim=16):
        super().__init__()
        self.fc = nn.Linear(z_dim, 512*2*2)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(512,512,4,2,1,bias=False), nn.BatchNorm2d(512), nn.ReLU(True), # 4x4
            nn.ConvTranspose2d(512,256,4,2,1,bias=False), nn.BatchNorm2d(256), nn.ReLU(True), # 8x8
            nn.ConvTranspose2d(256,128,4,2,1,bias=False), nn.BatchNorm2d(128), nn.ReLU(True), # 16x16
            nn.ConvTranspose2d(128, 64,4,2,1,bias=False), nn.BatchNorm2d(64),  nn.ReLU(True), # 32x32
            nn.ConvTranspose2d(64,  32,4,2,1,bias=False), nn.BatchNorm2d(32),  nn.ReLU(True), # 64x64
            nn.ConvTranspose2d(32,   1,4,2,1,bias=True),  nn.Tanh()                             # 128x128, [-1,1]
            #Tanh to force the reconstructed image into the same numeric range as training images. Tanh outputs [-1, 1]
        )

    def forward(self, z):
        h = self.fc(z)
        h = h.view(-1, 512, 2, 2)
        x_hat = self.net(h)
        return x_hat

class VAE(nn.Module):
    def __init__(self, z_dim=16):
        super().__init__()
        self.enc = Encoder(z_dim)
        self.dec = Decoder(z_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def forward(self, x):
        mu, logvar = self.enc(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.dec(z)
        return x_hat, mu, logvar, z

# --------------------------
# Loss
# --------------------------
def vae_loss(x, x_hat, mu, logvar, recon_weight=1.0, kld_weight=1.0):
    # inputs and outputs are in [-1,1]; use L1 or MSE. L1 preserves edges nicely for MR.
    recon = F.l1_loss(x_hat, x, reduction="mean")
    # KL( q(z|x) || N(0,1) ) = -0.5 * sum(1 + logσ² - μ² - σ²)
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_weight*recon + kld_weight*kld, recon, kld

# --------------------------
# Utilities
# --------------------------
def save_image_grid(tensor, path, nrow=8):
    tensor = (tensor.clamp(-1,1) + 1) * 0.5  # [-1,1] -> [0,1]
    vutils.save_image(tensor, path, nrow=nrow)

def visualize_latent_2d(Z, save_path, labels=None, title="Latent manifold (2D)"):
    Z = np.asarray(Z)
    if Z.shape[1] == 2:
        Z2 = Z
    else:
        if HAVE_UMAP:
            reducer = umap.UMAP(n_components=2, random_state=42, min_dist=0.1)
            Z2 = reducer.fit_transform(Z)
        else:
            Z2 = TSNE(n_components=2, init="pca", random_state=42, perplexity=30).fit_transform(Z)
    plt.figure(figsize=(6,6))
    if labels is not None:
        sc = plt.scatter(Z2[:,0], Z2[:,1], c=labels, s=6, cmap="Spectral", alpha=0.8)
        plt.colorbar(sc, fraction=0.046, pad=0.04)
    else:
        plt.scatter(Z2[:,0], Z2[:,1], s=6, alpha=0.7)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()

# --------------------------
# Main
# --------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str,
        default="/home/groups/comp3710/Preprocessed_OASIS",
        help="Root of Preprocessed OASIS on Rangpur")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--z_dim", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--kld_weight", type=float, default=1.0)
    parser.add_argument("--recon_weight", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--random_slice", action="store_true", help="Use random slice from volume (if NIfTI)")
    parser.add_argument("--center_slice", action="store_true", help="Force center slice (default)")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--outdir", type=str, default="./vae_oasis_out")
    args = parser.parse_args()

    if not args.center_slice and not args.random_slice:
        args.center_slice = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| CUDA name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    ds = OasisMR(args.data_root, image_size=args.image_size,
                 center_slice=args.center_slice, random_slice=args.random_slice)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True)

    model = VAE(z_dim=args.z_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)

    os.makedirs(args.outdir, exist_ok=True)

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    global_step = 0
    t0 = time.time()
    for epoch in range(1, args.epochs+1):
        model.train()
        running, running_recon, running_kld = 0.0, 0.0, 0.0
        for x in dl:
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                x_hat, mu, logvar, z = model(x)
                loss, recon, kld = vae_loss(x, x_hat, mu, logvar,
                                            recon_weight=args.recon_weight,
                                            kld_weight=args.kld_weight)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            running += loss.item()
            running_recon += recon.item()
            running_kld += kld.item()
            global_step += 1

        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"loss={running/len(dl):.4f} | recon={running_recon/len(dl):.4f} | kld={running_kld/len(dl):.4f}")

        # Save a small grid of reconstructions each epoch
        model.eval()
        with torch.no_grad():
            x = next(iter(dl))[:16].to(device)
            x_hat, mu, logvar, z = model(x)
            save_image_grid(x.cpu(),     os.path.join(args.outdir, f"epoch{epoch:03d}_input.png"), nrow=8)
            save_image_grid(x_hat.cpu(), os.path.join(args.outdir, f"epoch{epoch:03d}_recon.png"), nrow=8)

            # Random samples from prior N(0, I)
            z_rand = torch.randn(16, args.z_dim, device=device)
            x_gen = model.dec(z_rand)
            save_image_grid(x_gen.cpu(), os.path.join(args.outdir, f"epoch{epoch:03d}_samples.png"), nrow=8)

    print(f"Training time: {(time.time()-t0)/60:.1f} min")

    # ---------------- Manifold visualization ----------------
    # Encode all images (or a subset) -> latent mu; plot in 2D via UMAP/t-SNE
    model.eval()
    latents = []
    with torch.no_grad():
        for x in DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True):
            x = x.to(device, non_blocking=True)
            _, mu, _, _ = model(x)
            latents.append(mu.cpu().numpy())
    Z = np.concatenate(latents, axis=0)
    viz_path = os.path.join(args.outdir, "latent_manifold.png")
    visualize_latent_2d(Z, viz_path, labels=None,
                        title="OASIS VAE latent manifold (UMAP or t-SNE)")
    print("Saved manifold to:", viz_path)


if __name__ == "__main__":
    main()






