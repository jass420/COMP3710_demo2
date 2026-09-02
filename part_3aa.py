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

# ----------------------------
# 1) Load LFW and preprocess
# ----------------------------
lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4, color=False)

X = lfw_people.images            # (N, H, W), grayscale
Y = lfw_people.target            # (N,)
target_names = lfw_people.target_names
n_classes = len(target_names)

n_samples, h, w = X.shape
print("Total dataset size:")
print("n_samples:", n_samples)
print("image_h x image_w:", h, "x", w)

print("X_min:", X.min(), "X_max:", X.max())
# If your images are already in [0,1], no scaling is needed. Keep this guard just in case.
if X.max() > 1.0:
    X = X / 255.0

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.25
)

# Add channel dimension -> (N, 1, H, W)
X_train = X_train[:, np.newaxis, :, :].astype(np.float32)
X_test  = X_test[:,  np.newaxis, :, :].astype(np.float32)
y_train = y_train.astype(np.int64)
y_test  = y_test.astype(np.int64)

print("X_train shape:", X_train.shape)  # (N, 1, H, W)

# ----------------------------
# 2) Datasets and loaders
# ----------------------------
batch_size = 64
train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
test_ds  = TensorDataset(torch.from_numpy(X_test),  torch.from_numpy(y_test))

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, pin_memory=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ----------------------------
# 3) CNN model (2 conv layers @32 filters, 3x3)
# ----------------------------
class SimpleCNN(nn.Module):
    def __init__(self, h, w, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # downsample by 2 in H and W
        )
        # Calculate flattened dimension manually
        # After 3 MaxPool2d(2,2): h//8 x w//8, with 32 channels
        flat_dim = 32 * (h // 8) * (w // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = SimpleCNN(h, w, n_classes).to(device)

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
