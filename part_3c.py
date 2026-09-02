# pip install scikit-learn torch torchvision  (if needed)

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from torchvision import datasets, transforms
import math

from torch.utils.data import DataLoader
import torch, os

from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

mean = (0.4914, 0.4822, 0.4465)
std  = (0.2023, 0.1994, 0.2010)

train_tfms = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3))  # Cutout-like
])

test_tfms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

data_root = "./data"
trainset = datasets.CIFAR10(root=data_root, train=True,  download=True, transform=train_tfms)
testset  = datasets.CIFAR10(root=data_root, train=False, download=True, transform=test_tfms)

# Raw numpy backing arrays (transform does NOT change these)
X_train = trainset.data            # (50000, 32, 32, 3), uint8, RGB
y_train = np.array(trainset.targets)  # (50000,)

X_test  = testset.data
y_test  = np.array(testset.targets)

n_classes = len(trainset.classes)
print(X_train.shape, y_train.shape, n_classes)


# Use DataLoader tensors (don’t train on trainset.data directly)
batch_size = 512
num_workers = 0
#num_workers = max(2, (os.cpu_count() or 4) - 2)

train_loader = DataLoader(
    trainset, batch_size=batch_size, shuffle=True,
    num_workers=num_workers, pin_memory=True
)
test_loader = DataLoader(
    testset, batch_size=batch_size, shuffle=False,
    num_workers=num_workers, pin_memory=True
)


#Weight decay function
def param_groups_weight_decay(model, weight_decay: float):
    """
    Split parameters into two groups:
      1) with weight decay (Conv/Linear weights)
      2) without weight decay (BatchNorm/LayerNorm/GroupNorm params and all biases)
    """
    decay, no_decay = [], []
    norm_layers = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                   nn.GroupNorm, nn.LayerNorm, nn.InstanceNorm1d,
                   nn.InstanceNorm2d, nn.InstanceNorm3d)

    for module in model.modules():
        if isinstance(module, norm_layers):
            # all norm layer params -> no weight decay
            for p in module.parameters(recurse=False):
                if p.requires_grad:
                    no_decay.append(p)
        else:
            for name, p in module.named_parameters(recurse=False):
                if not p.requires_grad:
                    continue
                if name.endswith("bias"):
                    no_decay.append(p)
                else:
                    decay.append(p)

    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

def conv_bn_relu(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),  # 1) conv
        nn.BatchNorm2d(out_c),                                         # 2) BN
        nn.ReLU(inplace=True),                                         # 3) activation
    )
    

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 64),
            conv_bn_relu(64, 64),
            nn.MaxPool2d(2),               # 32 -> 16

            conv_bn_relu(64, 128),
            conv_bn_relu(128, 128),
            nn.MaxPool2d(2),               # 16 -> 8

            conv_bn_relu(128, 256),
            conv_bn_relu(256, 256),
            nn.MaxPool2d(2),               # 8 -> 4

            conv_bn_relu(256, 256),        # optional extra depth
            conv_bn_relu(256, 256),
            nn.MaxPool2d(2),               # 4 -> 2
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, n_classes)
        )
    def forward(self, x):
        x = self.features(x)
        return self.head(x)

model = TinyCNN().to(device)

wd = 5e-4
pg = param_groups_weight_decay(model, wd)

criterion = nn.CrossEntropyLoss()
#optimizer = optim.Adam(model.parameters(), lr=1e-3)

# (A) SGD + momentum (great on CIFAR-10)
optimizer = torch.optim.SGD(pg, lr=0.1, momentum=0.9, nesterov=True)

#Label smoothing


# --- Eval helper ---
@torch.no_grad()
def evaluate(loader):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        logits = model(xb)
        loss_sum += criterion(logits, yb).item() * xb.size(0)
        pred = logits.argmax(1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)
    return loss_sum / total, correct / total

# --- Train ---
# EPOCHS = 140
EPOCHS = 120

#LR scheduler + warmup
warm = LinearLR(optimizer, start_factor=0.01, total_iters=5)              # 5 warmup epochs
cos  = CosineAnnealingLR(optimizer, T_max=EPOCHS-5)
scheduler = SequentialLR(optimizer, [warm, cos], milestones=[5])

t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        logits = model(xb)              # logits, not softmax
        loss = criterion(logits, yb)    # uses smoothed labels internally
        loss.backward()
        optimizer.step()
    val_loss, val_acc = evaluate(test_loader)
    scheduler.step()
    # #Loss recalibration
    # if abs(val_loss - math.log(10)) < 0.01 and val_acc <= 0.11:
    #     # model is predicting ~uniform over 10 classes (loss ~ ln(10))
    #     print("Validation collapsed to chance. Reducing LR by 5×.")
    #     for g in optimizer.param_groups:
    #         g["lr"] *= 0.2


    print(f"Epoch {epoch:02d}: val_loss={val_loss:.4f}  val_acc={val_acc:.3f}")
print(f"Done in {(time.time()-t0)/60:.1f} min")



exit()



# # ----------------------------
# # 3) CNN model (Pytorch implementation)
# # ----------------------------
# class SimpleCNN(nn.Module):
#     def __init__(self, h, w, n_classes):
#         super().__init__()
#         self.features = nn.Sequential(
#             nn.Conv2d(1, 32, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(32, 32, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(2, 2)  # downsample by 2 in H and W
#         )
#         # compute flat dim dynamically
#         with torch.no_grad():
#             dummy = torch.zeros(1, 1, h, w)
#             feat = self.features(dummy)
#             flat_dim = feat.numel()
#         self.classifier = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(flat_dim, 128),
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.3),
#             nn.Linear(128, n_classes)
#         )

#     def forward(self, x):
#         x = self.features(x)
#         x = self.classifier(x)
#         return x

# model = SimpleCNN(h, w, n_classes).to(device)

# ----------------------------
# 4) Optimizer / Loss
# ----------------------------
criterion = nn.CrossEntropyLoss()          # sparse categorical cross-entropy
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ----------------------------
# 5) Train
# ----------------------------
epochs = 12
start_time = time.time()
for epoch in range(1, epochs + 1):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for xb, yb in train_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)

    train_loss = running_loss / total
    train_acc = correct / total

    # quick eval each epoch
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            preds = model(xb).argmax(1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    test_acc = correct / total
    print(f"Epoch {epoch:02d}: train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  test_acc={test_acc:.3f}")

end_time = time.time()
print(f"CNN training completed in {end_time - start_time:.2f} seconds")

# ----------------------------
# 6) Final evaluation + report
# ----------------------------
model.eval()
all_preds = []
with torch.no_grad():
    for xb, _ in test_loader:
        xb = xb.to(device, non_blocking=True)
        all_preds.append(model(xb).argmax(1).cpu().numpy())
y_pred = np.concatenate(all_preds, axis=0)

print("Accuracy:", (y_pred == y_test).mean())
print(classification_report(y_test, y_pred, target_names=target_names))
