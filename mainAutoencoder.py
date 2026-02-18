import h5py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import torchvision.models as models
import torchvision.transforms as transforms

from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, roc_curve

# TRAIN
with h5py.File('D:/Users/gp120/PycharmProjects/PythonProject/content/train64.h5', 'r') as f:
    train_images_all = np.array(f['images'])

train_df = pd.read_csv('D:/Users/gp120/PycharmProjects/PythonProject/content/train64.csv')

print("Train images:", train_images_all.shape)
print(train_df['indication_type'].value_counts())

# TEST
with h5py.File('D:/Users/gp120/PycharmProjects/PythonProject/content/test64.h5', 'r') as f:
    test_images_all = np.array(f['images'])

test_df = pd.read_csv('D:/Users/gp120/PycharmProjects/PythonProject/content/test64.csv')

train_mask = train_df['indication_type'] == 'good'
train_images = train_images_all[train_mask.values]

test_images = test_images_all

test_labels = (test_df['indication_type'] != 'good').astype(int).values


print("Train images:", train_images.shape)
print("Test images:", test_images.shape)
print("Test labels shape:", test_labels.shape)
print("Anomalies in test:", np.sum(test_labels))

train_images = train_images.astype('float32') / 255.0
test_images = test_images.astype('float32') / 255.0


class TextileDataset(Dataset):
    def __init__(self, images, labels=None):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = torch.tensor(self.images[idx]).permute(2, 0, 1)

        if self.labels is not None:
            label = torch.tensor(self.labels[idx])
            return img, label
        return img

train_dataset = TextileDataset(train_images)
test_dataset = TextileDataset(test_images, test_labels)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),  # 64→32
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 32→16
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 16→8
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 256, 3, stride=2, padding=1),  # 8→4
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Autoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

epochs = 50

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images in train_loader:
        images = images.to(device)

        outputs = model(images)
        loss = criterion(outputs, images)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}, Loss: {total_loss / len(train_loader):.6f}")

model.eval()
train_errors = []

with torch.no_grad():
    for images in train_loader:
        images = images.to(device)
        outputs = model(images)

        loss = torch.mean((images - outputs) ** 2, dim=[1, 2, 3])
        train_errors.extend(loss.cpu().numpy())

train_errors = np.array(train_errors)

threshold = train_errors.mean() + 3 * train_errors.std()
print("Threshold:", threshold)

test_errors = []
true_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)

        loss = torch.mean((images - outputs) ** 2, dim=[1, 2, 3])

        test_errors.extend(loss.cpu().numpy())
        true_labels.extend(labels.numpy())

test_errors = np.array(test_errors)
true_labels = np.array(true_labels)

predictions = (test_errors > threshold).astype(int)

print("ROC-AUC:", roc_auc_score(true_labels, test_errors))
print("\nConfusion Matrix:")
print(confusion_matrix(true_labels, predictions))
print("\nClassification Report:")
print(classification_report(true_labels, predictions))

fpr, tpr, _ = roc_curve(true_labels, test_errors)

plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

plt.hist(train_errors, bins=50, alpha=0.5, label="Train good")
plt.hist(test_errors, bins=50, alpha=0.5, label="Test")
plt.axvline(threshold, color='r', linestyle='--')
plt.legend()
plt.show()

print("Mean error GOOD:",
      np.mean(test_errors[test_labels == 0]))

print("Mean error ANOMALY:",
      np.mean(test_errors[test_labels == 1]))
