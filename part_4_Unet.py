#!/usr/bin/env python3
import os, time, random, argparse, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ===================== Dataset for Keras-slices layout =====================
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def _is_img(p: Path): return p.suffix.lower() in IMG_EXTS

class KerasSlicesSeg(Dataset):
    """
    Expects this layout under data_root:
      keras_png_slices_train/           (images)
      keras_png_slices_validate/        (images)
      keras_png_slices_test/            (images)
      keras_png_slices_seg_train/       (masks, integer labels)
      keras_png_slices_seg_validate/    (masks, integer labels)
      keras_png_slices_seg_test/        (masks, integer labels)
    """
    def __init__(self, root, split, num_classes, image_size=256, augment=False):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.num_classes = int(num_classes)
        self.image_size = int(image_size)
        self.augment = bool(augment)

        map_img = {
            "train": "keras_png_slices_train",
            "val":   "keras_png_slices_validate",
            "test":  "keras_png_slices_test",
        }
        map_msk = {
            "train": "keras_png_slices_seg_train",
            "val":   "keras_png_slices_seg_validate",
            "test":  "keras_png_slices_seg_test",
        }
        if split not in map_img:
            raise ValueError(f"split must be one of train/val/test, got {split}")

        img_dir = self.root / map_img[split]
        msk_dir = self.root / map_msk[split]
        if not img_dir.exists() or not msk_dir.exists():
            raise FileNotFoundError(f"Missing expected split folders:\n{img_dir}\n{msk_dir}")

        # Pair by converting case_ to seg_ prefix for mask matching
        img_paths = sorted([p for p in img_dir.iterdir() if p.is_file() and _is_img(p)])
        pairs = []
        missing = 0
        for ip in img_paths:
            # Convert case_XXX_slice_Y.nii.png to seg_XXX_slice_Y.nii.png
            mask_name = ip.name.replace("case_", "seg_")
            mp = msk_dir / mask_name
            if mp.exists() and _is_img(mp):
                pairs.append((ip, mp))
            else:
                missing += 1
        if not pairs:
            raise FileNotFoundError("No paired images/masks found with matching filenames.")
        if missing:
            print(f"[WARN] {missing} image(s) had no matching mask and were skipped.")

        self.pairs = pairs

    def __len__(self): return len(self.pairs)

    def _load_img(self, p: Path):
        # grayscale float32 in [0,1] -> normalize to [-1,1]
        im = Image.open(p)
        if im.mode != "L":
            im = im.convert("L")
        im = im.resize((self.image_size, self.image_size), resample=Image.BILINEAR)
        x = np.asarray(im, dtype=np.float32) / 255.0
        x = (x - 0.5) / 0.5  # [-1,1]
        return x

    def _load_mask(self, p: Path):
        # integer labels expected (0..C-1)
        m = Image.open(p)
        if m.mode != "L":
            m = m.convert("L")
        m = m.resize((self.image_size, self.image_size), resample=Image.NEAREST)
        y = np.asarray(m, dtype=np.int64)

        # Remap common mask values to class indices
        # Handle values like [0, 85, 170, 255] -> [0, 1, 2, 3]
        unique_vals = np.unique(y)
        if len(unique_vals) <= self.num_classes and y.max() > self.num_classes - 1:
            # Create mapping from unique values to sequential class indices
            value_map = {val: idx for idx, val in enumerate(sorted(unique_vals))}
            y_mapped = np.zeros_like(y)
            for old_val, new_val in value_map.items():
                y_mapped[y == old_val] = new_val
            y = y_mapped

        # Sanity check: ensure labels are in valid range
        if y.max() >= self.num_classes or y.min() < 0:
            raise ValueError(
                f"Mask '{p.name}' has label outside [0,{self.num_classes-1}] "
                f"(min={int(y.min())}, max={int(y.max())}). Please remap your masks or set num_classes accordingly."
            )
        return y

    def __getitem__(self, idx):
        ip, mp = self.pairs[idx]
        x = self._load_img(ip)
        y = self._load_mask(mp)

        # paired augmentations (train only)
        if self.augment:
            if random.random() < 0.5:
                x = np.fliplr(x).copy(); y = np.fliplr(y).copy()
            if random.random() < 0.5:
                x = np.flipud(x).copy(); y = np.flipud(y).copy()
            k = random.randint(0,3)
            if k:
                x = np.rot90(x, k).copy(); y = np.rot90(y, k).copy()

        x = torch.from_numpy(x).unsqueeze(0).float()  # (1,H,W)
        y = torch.from_numpy(y).long()                # (H,W)
        return x, y

# ===================== U-Net =====================
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)

class UNet2D(nn.Module):
    def __init__(self, in_channels=1, num_classes=4, base=64):
        super().__init__()
        self.inc   = DoubleConv(in_channels, base)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base, base*2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base*2, base*4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base*4, base*8))
        self.bot   = DoubleConv(base*8, base*16)
        self.up3   = nn.ConvTranspose2d(base*16, base*8, 2, 2)
        self.conv3 = DoubleConv(base*16, base*8)
        self.up2   = nn.ConvTranspose2d(base*8, base*4, 2, 2)
        self.conv2 = DoubleConv(base*8, base*4)
        self.up1   = nn.ConvTranspose2d(base*4, base*2, 2, 2)
        self.conv1 = DoubleConv(base*4, base*2)
        self.up0   = nn.ConvTranspose2d(base*2, base, 2, 2)
        self.conv0 = DoubleConv(base*2, base)
        self.outc  = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        xb = self.bot(x4)

        # Upsample and match sizes with skip connections
        u3 = self.up3(xb)
        u3 = F.interpolate(u3, size=x4.shape[2:], mode='bilinear', align_corners=False)
        u3 = self.conv3(torch.cat([u3, x4], dim=1))

        u2 = self.up2(u3)
        u2 = F.interpolate(u2, size=x3.shape[2:], mode='bilinear', align_corners=False)
        u2 = self.conv2(torch.cat([u2, x3], dim=1))

        u1 = self.up1(u2)
        u1 = F.interpolate(u1, size=x2.shape[2:], mode='bilinear', align_corners=False)
        u1 = self.conv1(torch.cat([u1, x2], dim=1))

        u0 = self.up0(u1)
        u0 = F.interpolate(u0, size=x1.shape[2:], mode='bilinear', align_corners=False)
        u0 = self.conv0(torch.cat([u0, x1], dim=1))

        return self.outc(u0)  # (N,C,H,W)

# ===================== Losses & Metrics =====================
def one_hot(labels: torch.Tensor, num_classes: int):
    return F.one_hot(labels, num_classes=num_classes).permute(0,3,1,2).float()

def soft_dice_loss(logits, targets, eps=1e-6):
    probs = torch.softmax(logits, dim=1)           # (N,C,H,W)
    tgt1h = one_hot(targets, probs.shape[1])       # (N,C,H,W)
    dims = (0,2,3)
    intersect = torch.sum(probs * tgt1h, dims)
    denom     = torch.sum(probs + tgt1h, dims).clamp_min(eps)
    dice      = (2 * intersect + eps) / (denom + eps)
    return 1.0 - dice.mean()

@torch.no_grad()
def dice_per_class(logits, targets, num_classes, eps=1e-6):
    preds = torch.argmax(logits, dim=1)
    dsc = []
    for c in range(num_classes):
        p = (preds == c).float()
        t = (targets == c).float()
        inter = (p*t).sum()
        denom = p.sum() + t.sum()
        dsc.append(((2*inter + eps) / (denom + eps)).item())
    return dsc

# ===================== Train / Eval / Viz =====================
def train_one_epoch(model, loader, opt, scaler, device, num_classes, ce_w=1.0, dice_w=1.0):
    model.train()
    loss_sum = ce_sum = dl_sum = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(device.type=="cuda")):
            logits = model(x)
            ce = F.cross_entropy(logits, y)
            dl = soft_dice_loss(logits, y)
            loss = ce_w*ce + dice_w*dl
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
        loss_sum += loss.item(); ce_sum += ce.item(); dl_sum += dl.item()
    n = len(loader)
    return loss_sum/n, ce_sum/n, dl_sum/n

@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    loss_sum = ce_sum = dl_sum = 0.0
    dsc_accum = np.zeros(num_classes, dtype=np.float64); n_batches = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        ce = F.cross_entropy(logits, y)
        dl = soft_dice_loss(logits, y)
        loss = ce + dl
        loss_sum += loss.item(); ce_sum += ce.item(); dl_sum += dl.item()
        dsc = dice_per_class(logits, y, num_classes)
        dsc_accum += np.array(dsc); n_batches += 1
    dsc_mean = (dsc_accum / max(1,n_batches)).tolist()
    return loss_sum/n_batches, ce_sum/n_batches, dl_sum/n_batches, dsc_mean

@torch.no_grad()
def save_viz(model, loader, device, outdir, num_classes, max_images=8):
    os.makedirs(outdir, exist_ok=True)
    # A small fixed palette; extend if needed
    base_cmap = np.array([
        [0,0,0],[255,0,0],[0,255,0],[0,0,255],[255,255,0],
        [255,0,255],[0,255,255],[255,128,0],[128,0,255],[0,128,255]
    ], dtype=np.uint8)
    def colorize(mask):
        h, w = mask.shape
        out = np.zeros((h,w,3), dtype=np.uint8)
        for c in range(num_classes):
            color = base_cmap[c % len(base_cmap)]
            out[mask==c] = color
        return out

    saved = 0
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        imgs  = x.cpu().numpy()  # (N,1,H,W), in [-1,1]
        gts   = y.numpy()
        for i in range(preds.shape[0]):
            if saved >= max_images: return
            img = ((imgs[i,0] + 1.0) * 0.5 * 255.0).clip(0,255).astype(np.uint8)
            panel = np.concatenate([
                np.stack([img,img,img],axis=-1),
                colorize(gts[i]),
                colorize(preds[i])
            ], axis=1)
            Image.fromarray(panel).save(os.path.join(outdir, f"viz_{saved:03d}.png"))
            saved += 1

# ===================== Main =====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True, help="Root folder containing keras_* subfolders")
    ap.add_argument("--num_classes", type=int, required=True, help="#classes including background")
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=0)  # 0 on Windows
    ap.add_argument("--outdir", type=str, default="./unet_out")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--ckpt", type=str, default="", help="Path to checkpoint (.pt) for eval_only")
    ap.add_argument("--base_channels", type=int, default=64, help="U-Net base width (e.g., 32/48/64)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| CUDA:", torch.cuda.get_device_name(0) if device.type=="cuda" else "cpu")
    torch.backends.cudnn.benchmark = True

    # Datasets/loaders
    train_ds = KerasSlicesSeg(args.data_root, "train", args.num_classes, args.image_size, augment=True)
    val_ds   = KerasSlicesSeg(args.data_root, "val",   args.num_classes, args.image_size, augment=False)
    test_ds  = KerasSlicesSeg(args.data_root, "test",  args.num_classes, args.image_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=max(1,args.batch_size), shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=max(1,args.batch_size), shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    # Model / Optim
    model = UNet2D(in_channels=1, num_classes=args.num_classes, base=args.base_channels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type=="cuda"))

    os.makedirs(args.outdir, exist_ok=True)

    # Eval-only (demo)
    if args.eval_only:
        if args.ckpt and os.path.isfile(args.ckpt):
            ckpt = torch.load(args.ckpt, map_location=device)
            state = ckpt.get("model", ckpt)
            model.load_state_dict(state)
            print(f"Loaded checkpoint: {args.ckpt}")
        te_loss, te_ce, te_dl, te_dsc = evaluate(model, test_loader, device, args.num_classes)
        print(f"TEST: loss={te_loss:.4f} CE={te_ce:.4f} DiceLoss={te_dl:.4f} "
              f"| DSC per class={['%.3f'%d for d in te_dsc]} mean={np.mean(te_dsc):.3f}")
        save_viz(model, test_loader, device, os.path.join(args.outdir, "viz_test"),
                 args.num_classes, max_images=12)
        return

    # Train
    best_mean = -1.0
    t0 = time.time()
    for ep in range(1, args.epochs+1):
        tr_loss, tr_ce, tr_dl = train_one_epoch(model, train_loader, opt, scaler, device, args.num_classes)
        va_loss, va_ce, va_dl, va_dsc = evaluate(model, val_loader, device, args.num_classes)
        va_mean = float(np.mean(va_dsc))
        print(f"Epoch {ep:03d}/{args.epochs} | "
              f"train: loss={tr_loss:.4f} ce={tr_ce:.4f} dl={tr_dl:.4f} || "
              f"val: loss={va_loss:.4f} ce={va_ce:.4f} dl={va_dl:.4f} | "
              f"DSC={['%.3f'%d for d in va_dsc]} mean={va_mean:.3f}")

        if va_mean > best_mean:
            best_mean = va_mean
            ckpt_path = os.path.join(args.outdir, "unet_best.pt")
            torch.save({"model": model.state_dict(),
                        "num_classes": args.num_classes,
                        "image_size": args.image_size,
                        "base_channels": args.base_channels}, ckpt_path)
            print(f"  ↳ Saved best checkpoint (mean DSC={best_mean:.3f}) to {ckpt_path}")

        if ep == 1 or ep % 5 == 0:
            save_viz(model, val_loader, device, os.path.join(args.outdir, f"viz_val_ep{ep:03d}"),
                     args.num_classes, max_images=6)

    print(f"Training time: {(time.time()-t0)/60:.1f} min")

    # Final test
    te_loss, te_ce, te_dl, te_dsc = evaluate(model, test_loader, device, args.num_classes)
    print(f"TEST: loss={te_loss:.4f} CE={te_ce:.4f} DiceLoss={te_dl:.4f} | "
          f"DSC per class={['%.3f'%d for d in te_dsc]} mean={np.mean(te_dsc):.3f}")
    save_viz(model, test_loader, device, os.path.join(args.outdir, "viz_test"),
             args.num_classes, max_images=12)

if __name__ == "__main__":
    main()
