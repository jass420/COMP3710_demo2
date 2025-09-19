#!/usr/bin/env python3
import os, math, random, argparse, time
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import make_grid, save_image

# ----------------------------
# Dataset: load all images from a single folder
# ----------------------------
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

class SingleFolderImages(Dataset):
    def __init__(self, data_dir, image_size=128, recursive=False, center_crop=False):
        self.data_dir = Path(data_dir)
        self.image_size = int(image_size)
        self.center_crop = bool(center_crop)
        it = self.data_dir.rglob("*") if recursive else self.data_dir.iterdir()
        self.paths = [p for p in it if p.is_file() and p.suffix.lower() in IMG_EXTS]
        if not self.paths:
            raise FileNotFoundError(f"No image files found under {self.data_dir}")
        self.paths.sort()

    def __len__(self): return len(self.paths)

    def _center_square(self, im: Image.Image):
        if im.width == im.height: return im
        s = min(im.width, im.height)
        l = (im.width  - s) // 2
        t = (im.height - s) // 2
        return im.crop((l, t, l+s, t+s))

    def __getitem__(self, idx):
        p = self.paths[idx]
        im = Image.open(p)
        if im.mode != "L":  # grayscale 1-channel
            im = im.convert("L")
        if self.center_crop:
            im = self._center_square(im)
        im = im.resize((self.image_size, self.image_size), resample=Image.BILINEAR)
        x = np.asarray(im, dtype=np.float32) / 255.0
        x = (x - 0.5) / 0.5                      # [-1, 1] for Tanh
        x = torch.from_numpy(x).unsqueeze(0)     # (1,H,W)
        return x

# ----------------------------
# DiffAugment (translation + cutout) suitable for grayscale
# ----------------------------
import torch.nn.functional as F

def rand_translation(x, ratio=0.125):
    # x: (N,C,H,W). Random integer shifts up to ratio*H/W
    N, C, H, W = x.shape
    dx = int(H * ratio)
    dy = int(W * ratio)
    shift_x = torch.randint(-dx, dx+1, (N,1,1,1), device=x.device)
    shift_y = torch.randint(-dy, dy+1, (N,1,1,1), device=x.device)
    grid_y, grid_x = torch.meshgrid(torch.arange(H, device=x.device),
                                    torch.arange(W, device=x.device), indexing="ij")
    grid_y = (grid_y.unsqueeze(0) - shift_x).clamp(0, H-1)
    grid_x = (grid_x.unsqueeze(0) - shift_y).clamp(0, W-1)
    return x.gather(2, grid_y.expand(N, C, H, W)).gather(3, grid_x.expand(N, C, H, W))

def rand_cutout(x, p=0.5, scale=(0.02, 0.15), ratio=(0.3, 3.3)):
    if torch.rand(1, device=x.device).item() > p:
        return x
    N, C, H, W = x.shape
    area = H * W
    target_area = torch.empty(N, device=x.device).uniform_(scale[0], scale[1]) * area
    aspect = torch.exp(torch.empty(N, device=x.device).uniform_(math.log(ratio[0]), math.log(ratio[1])))
    h = torch.clamp((target_area * aspect).sqrt().long(), 1, H)
    w = torch.clamp((target_area / aspect).sqrt().long(), 1, W)
    for i in range(N):
        h_i = h[i].item()
        w_i = w[i].item()
        top_i = torch.randint(0, max(1, H - h_i + 1), (1,), device=x.device).item()
        left_i = torch.randint(0, max(1, W - w_i + 1), (1,), device=x.device).item()
        x[i, :, top_i:top_i+h_i, left_i:left_i+w_i] = 0
    return x

def diff_augment(x):
    x = rand_translation(x, ratio=0.125)
    x = rand_cutout(x, p=0.5)
    return x

# ----------------------------
# Model blocks
# ----------------------------
def sn(m, use_sn: bool):
    return nn.utils.spectral_norm(m) if use_sn else m

class GenBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(True),
        )
    def forward(self, x): return self.net(x)

class DisBlock(nn.Module):
    def __init__(self, in_c, out_c, use_sn=True):
        super().__init__()
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_c, out_c, 4, 2, 1, bias=False), use_sn),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x): return self.net(x)

class Generator(nn.Module):
    def __init__(self, z_dim=128, base=64, out_channels=1, image_size=128):
        super().__init__()
        assert image_size in [64,128,256], "image_size must be 64/128/256"
        n_ups = int(math.log2(image_size) - 2)  # from 4x4 -> image_size
        ch = [base*8, base*4, base*2, base, base//2, base//4][:n_ups]
        layers = [
            nn.ConvTranspose2d(z_dim, ch[0], 4, 1, 0, bias=False),
            nn.BatchNorm2d(ch[0]),
            nn.ReLU(True),
        ]
        for i in range(len(ch)-1):
            layers.append(GenBlock(ch[i], ch[i+1]))
        layers += [nn.ConvTranspose2d(ch[-1], out_channels, 4, 2, 1, bias=False), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, z):  # (N, z_dim, 1, 1)
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, base=64, in_channels=1, image_size=128, use_sn=True):
        super().__init__()
        assert image_size in [64,128,256]
        n_downs = int(math.log2(image_size) - 2)
        #Halving spatial size (WxH)
        ch = [base//2, base, base*2, base*4, base*8, base*8][:n_downs]
        layers = [sn(nn.Conv2d(in_channels, ch[0], 4, 2, 1, bias=False), use_sn),
                  nn.LeakyReLU(0.2, inplace=True)]
        for i in range(len(ch)-1):
            layers.append(DisBlock(ch[i], ch[i+1], use_sn=use_sn))
        layers.append(sn(nn.Conv2d(ch[-1], 1, 4, 1, 0, bias=False), use_sn))  # 4x4 -> 1
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(diff_augment(x)).view(-1)  # hinge expects logits (N,)

# ----------------------------
# Utils
# ----------------------------
@torch.no_grad()
def save_samples(G, z_fixed, outdir, step, use_ema=False, nrow=8):
    G.eval()
    fakes = G(z_fixed).cpu()
    grid = make_grid(fakes, nrow=nrow, normalize=True, value_range=(-1,1))
    os.makedirs(outdir, exist_ok=True)
    tag = "ema" if use_ema else "g"
    save_image(grid, os.path.join(outdir, f"samples_{tag}_{step:06d}.png"))

def plot_losses(g_losses, d_losses, outdir):
    os.makedirs(outdir, exist_ok=True)
    plt.figure()
    plt.plot(g_losses, label="G")
    plt.plot(d_losses, label="D")
    plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(outdir, "loss_curve.png")); plt.close()

def update_ema(ema_model, model, beta=0.999):
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema_model.state_dict().items():
            v.copy_(v * beta + msd[k] * (1.0 - beta))

# ----------------------------
# Training (hinge + R1, AMP, EMA)
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--outdir", type=str, default="./gan_out")
    ap.add_argument("--image_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--z_dim", type=int, default=128)
    ap.add_argument("--g_base", type=int, default=64)
    ap.add_argument("--d_base", type=int, default=64)
    ap.add_argument("--lr_g", type=float, default=2e-4)
    ap.add_argument("--lr_d", type=float, default=2e-4)
    ap.add_argument("--beta1", type=float, default=0.0)
    ap.add_argument("--beta2", type=float, default=0.9)
    ap.add_argument("--num_workers", type=int, default=0)  # Windows-safe
    ap.add_argument("--sn_d", action="store_true")
    ap.add_argument("--r1_every", type=int, default=16)   # apply R1 every N steps
    ap.add_argument("--r1_gamma", type=float, default=10.0)
    ap.add_argument("--ema_beta", type=float, default=0.999)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--center_crop", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| CUDA:", torch.cuda.get_device_name(0) if device.type=="cuda" else "cpu")
    torch.backends.cudnn.benchmark = True

    ds = SingleFolderImages(args.data_dir, image_size=args.image_size,
                            recursive=args.recursive, center_crop=args.center_crop)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=False)

    G = Generator(z_dim=args.z_dim, base=args.g_base, out_channels=1, image_size=args.image_size).to(device)
    D = Discriminator(base=args.d_base, in_channels=1, image_size=args.image_size, use_sn=args.sn_d).to(device)
    G_ema = Generator(z_dim=args.z_dim, base=args.g_base, out_channels=1, image_size=args.image_size).to(device)
    G_ema.load_state_dict(G.state_dict()); G_ema.eval()

    optG = torch.optim.Adam(G.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2))

    scalerG = torch.amp.GradScaler("cuda", enabled=(device.type=="cuda"))
    scalerD = torch.amp.GradScaler("cuda", enabled=(device.type=="cuda"))

    # Fixed noise for snapshots
    z_fixed = torch.randn(64, args.z_dim, 1, 1, device=device)

    step = 0
    g_losses, d_losses = [], []
    t0 = time.time()

    for epoch in range(1, args.epochs+1):
        for real in dl:
            real = real.to(device, non_blocking=True)
            bs = real.size(0)
            z  = torch.randn(bs, args.z_dim, 1, 1, device=device)

            # ---------- Discriminator (hinge) ----------
            with torch.amp.autocast("cuda", enabled=(device.type=="cuda")):
                fake = G(z).detach()
                real_logits = D(real)           # (N,)
                fake_logits = D(fake)           # (N,)
                d_loss = (nn.ReLU()(1.0 - real_logits).mean() +
                          nn.ReLU()(1.0 + fake_logits).mean())

            optD.zero_grad(set_to_none=True)
            scalerD.scale(d_loss).backward()
            scalerD.step(optD)
            scalerD.update()

            # R1 regularization on real (every r1_every steps)
            if args.r1_every > 0 and (step % args.r1_every == 0):
                real.requires_grad_(True)
                real_logits = D(real)
                grad_real = torch.autograd.grad(
                    outputs=real_logits.sum(), inputs=real,
                    create_graph=True, retain_graph=True, only_inputs=True
                )[0]
                grad_penalty = grad_real.pow(2).reshape(bs, -1).sum(dim=1).mean()
                r1_loss = (args.r1_gamma / 2.0) * grad_penalty
                optD.zero_grad(set_to_none=True)
                r1_loss.backward()
                optD.step()
                real = real.detach()

            # ---------- Generator (hinge) ----------
            z  = torch.randn(bs, args.z_dim, 1, 1, device=device)
            with torch.amp.autocast("cuda", enabled=(device.type=="cuda")):
                fake = G(z)
                fake_logits = D(fake)
                g_loss = -fake_logits.mean()

            optG.zero_grad(set_to_none=True)
            scalerG.scale(g_loss).backward()
            scalerG.step(optG)
            scalerG.update()

            # EMA update
            update_ema(G_ema, G, beta=args.ema_beta)

            g_losses.append(g_loss.item()); d_losses.append(d_loss.item())
            step += 1

            if step % args.save_every == 0:
                save_samples(G,     z_fixed, os.path.join(args.outdir, "samples"), step, use_ema=False)
                save_samples(G_ema, z_fixed, os.path.join(args.outdir, "samples"), step, use_ema=True)
                print(f"step {step} | D {d_loss.item():.3f} | G {g_loss.item():.3f}")

        # end epoch snapshot
        save_samples(G_ema, z_fixed, os.path.join(args.outdir, "samples"), step, use_ema=True)
        print(f"Epoch {epoch}/{args.epochs} | last D {d_losses[-1]:.3f} | last G {g_losses[-1]:.3f}")

    print(f"Training time: {(time.time()-t0)/60:.1f} min")
    os.makedirs(args.outdir, exist_ok=True)
    torch.save({"G": G.state_dict(), "D": D.state_dict(), "G_ema": G_ema.state_dict(),
                "z_dim": args.z_dim, "image_size": args.image_size},
               os.path.join(args.outdir, "gan_last.pt"))
    plot_losses(g_losses, d_losses, args.outdir)
    print(f"Saved samples/, loss_curve.png, gan_last.pt -> {args.outdir}")

if __name__ == "__main__":
    main()
