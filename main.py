import h5py
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# TRAIN
with h5py.File('D:/Users/gp120/PycharmProjects/PythonProject/content/train64.h5', 'r') as f:
    train_images = np.array(f['images'])

train_df = pd.read_csv('D:/Users/gp120/PycharmProjects/PythonProject/content/train64.csv')

# TEST
with h5py.File('D:/Users/gp120/PycharmProjects/PythonProject/content/test64.h5', 'r') as f:
    test_images = np.array(f['images'])

test_df = pd.read_csv('D:/Users/gp120/PycharmProjects/PythonProject/content/test64.csv')

train_labels = train_df['indication_value'].values
test_labels = test_df['indication_value'].values

print(np.bincount(train_labels))

#Нормализация и преобразование в серые (1 канал)
train_images = train_images.astype(np.float32) / 255.0
test_images = test_images.astype(np.float32) / 255.0

if train_images.shape[-1] == 3:
    train_images = np.mean(train_images, axis=3, keepdims=True)  # (N,H,W,1)
    test_images = np.mean(test_images, axis=3, keepdims=True)

class FabricDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = torch.tensor(self.images[idx]).permute(2, 0, 1)  # (H,W,C) → (C,H,W)
        label = torch.tensor(self.labels[idx]).long()
        return image, label

train_dataset = FabricDataset(train_images, train_labels)
test_dataset = FabricDataset(test_images, test_labels)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64 → 32

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32 → 16

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16 → 8

            nn.Dropout(0.25)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 6)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)

epochs = 25

for epoch in range(epochs):
    model.train()
    running_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss / len(train_loader):.4f}")

model.eval()
all_preds = []
all_probs = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        #вероятности через softmax
        probs = torch.softmax(outputs, dim=1)

        #предсказанный класс
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import numpy as np

#расчет Accuracy
accuracy = accuracy_score(all_labels, all_preds)
print("Accuracy:", accuracy)

#расчет Precision / Recall / F1
from sklearn.metrics import precision_score, recall_score, f1_score

precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
print("\nConfusion Matrix:")
print(cm)

#расчет ROC-AUC (многоклассовый)
roc_auc = roc_auc_score(
    np.array(all_labels),
    np.array(all_probs),
    multi_class='ovr',
    average='weighted'
)

print("\nROC-AUC:", roc_auc)

# Полный отчёт по классам
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, zero_division=0))
