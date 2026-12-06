import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

from models.mlp import GestureMLP

BASE = os.path.join(os.path.dirname(__file__), "..")
TRAIN_CSV = os.path.join(BASE, "data", "raw", "gestures_train.csv")
TEST_CSV = os.path.join(BASE, "data", "raw", "gestures_test.csv")
MODEL_DIR = os.path.join(BASE, "saved_models")
DOCS_DIR = os.path.join(BASE, "docs")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

EPOCHS = 60
BATCH_SIZE = 32
LR = 0.001
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

# 1. Chargement : train/val sur une session, test sur une AUTRE session
df_train = pd.read_csv(TRAIN_CSV)
df_test = pd.read_csv(TEST_CSV)

classes = sorted(df_train["label"].unique().tolist())
label_to_id = {name: i for i, name in enumerate(classes)}
print("Classes:", label_to_id)


def to_xy(df):
    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].map(label_to_id).values.astype(np.int64)
    return X, y


X_all, y_all = to_xy(df_train)
X_test, y_test = to_xy(df_test)

# 2. Séparation train / validation (sur la session d'entraînement seulement)
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all, test_size=0.20, stratify=y_all, random_state=SEED)
print(f"Train: {len(X_train)} | Val: {len(X_val)} | "
      f"Test (autre session): {len(X_test)}")


def make_loader(X, y, shuffle):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


train_loader = make_loader(X_train, y_train, True)
val_loader = make_loader(X_val, y_val, False)

# 3. Modèle (poids de classes : corrige le déséquilibre de "aim")
model = GestureMLP(input_size=63, num_classes=len(classes))
counts = np.bincount(y_train, minlength=len(classes))
weights = torch.tensor(len(y_train) / (len(classes) * counts),
                       dtype=torch.float32)
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


def evaluate(loader):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb)
            total_loss += criterion(out, yb).item() * len(xb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(xb)
    return total_loss / n, correct / n


# 4. Entraînement
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val_acc = 0.0
best_path = os.path.join(MODEL_DIR, "mlp_best.pt")

for epoch in range(1, EPOCHS + 1):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

    tr_loss, tr_acc = evaluate(train_loader)
    va_loss, va_acc = evaluate(val_loader)
    history["train_loss"].append(tr_loss)
    history["val_loss"].append(va_loss)
    history["train_acc"].append(tr_acc)
    history["val_acc"].append(va_acc)

    if va_acc >= best_val_acc:
        best_val_acc = va_acc
        torch.save(model.state_dict(), best_path)

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | train acc {tr_acc:.3f} | "
              f"val acc {va_acc:.3f} | val loss {va_loss:.3f}")

print(f"\nMeilleure précision validation: {best_val_acc:.3f}")

# 5. Évaluation finale sur la session de TEST indépendante
model.load_state_dict(torch.load(best_path))
model.eval()
with torch.no_grad():
    preds = model(torch.from_numpy(X_test)).argmax(1).numpy()

test_acc = (preds == y_test).mean()
print("\n=== Résultats sur la session de TEST indépendante ===")
print(f"Précision test: {test_acc:.3f}\n")
print(classification_report(y_test, preds, labels=range(len(classes)),
                            target_names=classes, digits=3, zero_division=0))

# 6. Sauvegarde des classes (utile pour le temps réel)
with open(os.path.join(MODEL_DIR, "classes.json"), "w") as f:
    json.dump(classes, f)

# 7. Courbes
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(history["train_loss"], label="train")
ax[0].plot(history["val_loss"], label="validation")
ax[0].set_title("Loss")
ax[0].set_xlabel("Epoch")
ax[0].legend()
ax[1].plot(history["train_acc"], label="train")
ax[1].plot(history["val_acc"], label="validation")
ax[1].set_title("Accuracy")
ax[1].set_xlabel("Epoch")
ax[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(DOCS_DIR, "training_curves.png"), dpi=150)

# 8. Matrice de confusion
cm = confusion_matrix(y_test, preds, labels=range(len(classes)))
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(classes)))
ax.set_xticklabels(classes, rotation=45)
ax.set_yticks(range(len(classes)))
ax.set_yticklabels(classes)
for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Prédit")
ax.set_ylabel("Réel")
ax.set_title("Matrice de confusion (session test indépendante)")
plt.colorbar(im)
plt.tight_layout()
plt.savefig(os.path.join(DOCS_DIR, "confusion_matrix.png"), dpi=150)
print("\nGraphiques sauvegardés dans docs/")
plt.show()