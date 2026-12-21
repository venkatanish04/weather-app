from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATASET_PATH = Path(__file__).resolve().parent.parent / "Multi-class Weather Dataset"
IMG_SIZE = 64
HIDDEN_SIZE = 64
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data():
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = datasets.ImageFolder(DATASET_PATH, transform=transform)
    class_indices = [[] for _ in dataset.classes]
    for index, (_, label) in enumerate(dataset.samples):
        class_indices[label].append(index)

    generator = torch.Generator().manual_seed(42)
    train_indices, test_indices = [], []
    for indices in class_indices:
        permutation = torch.randperm(len(indices), generator=generator).tolist()
        split_index = int(0.8 * len(indices))
        train_indices.extend(indices[position] for position in permutation[:split_index])
        test_indices.extend(indices[position] for position in permutation[split_index:])

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    print("Classes:", dataset.classes)
    print(f"Training images: {len(train_indices)}, Testing images: {len(test_indices)}")
    return train_loader, test_loader, dataset.classes


class WeatherLSTMClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=3 * IMG_SIZE,
            hidden_size=HIDDEN_SIZE,
            batch_first=True,
        )
        self.classifier = nn.Linear(HIDDEN_SIZE, num_classes)

    def forward(self, images):
        batch_size, _, height, _ = images.shape
        rows = images.permute(0, 2, 1, 3).reshape(batch_size, height, -1)
        outputs, _ = self.lstm(rows)
        return self.classifier(outputs[:, -1, :])


def build_model(num_classes):
    model = WeatherLSTMClassifier(num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    return model, criterion, optimizer


def train_model(model, train_loader, criterion, optimizer):
    losses, accuracies = [], []
    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        losses.append(total_loss / total)
        accuracies.append(correct / total)
        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"Loss: {losses[-1]:.4f}, Accuracy: {accuracies[-1]:.4f}"
        )
    return losses, accuracies


def evaluate_model(model, test_loader, class_names):
    model.eval()
    predictions, labels = [], []
    with torch.no_grad():
        for images, batch_labels in test_loader:
            outputs = model(images.to(DEVICE))
            predictions.append(outputs.argmax(1).cpu())
            labels.append(batch_labels)

    predictions = torch.cat(predictions)
    labels = torch.cat(labels)
    accuracy = (predictions == labels).float().mean().item()
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(classification_report(
        labels.numpy(),
        predictions.numpy(),
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=3,
        zero_division=0,
    ))
    return predictions, labels


def main():
    torch.manual_seed(42)
    train_loader, test_loader, class_names = load_data()
    model, criterion, optimizer = build_model(len(class_names))
    model.to(DEVICE)
    print(model)
    train_model(model, train_loader, criterion, optimizer)
    evaluate_model(model, test_loader, class_names)


if __name__ == "__main__":
    main()
