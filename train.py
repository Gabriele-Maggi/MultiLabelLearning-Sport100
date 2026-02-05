import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from model import Model  # Importing the class we made


def train_model():
    # 1. Hyperparameters
    BATCH_SIZE = 128
    NUM_EPOCHS = 10
    LEARNING_RATE = 0.001
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Note: On newer Macs, use "mps" for hardware acceleration
    if torch.backends.mps.is_available():
        DEVICE = torch.device("mps")

    DATA_DIR = "exam_dataset"

    # 2. Data Preparation
    model_instance = Model(num_classes=100)
    transform = model_instance.get_preprocessing()

    train_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/train", transform=transform)
    valid_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/valid", transform=transform)
    test_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/test", transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(train_dataset.classes)
    print(f"Device: {DEVICE}")
    print(f"Detected Classes: {num_classes}")

    # 3. Model, Loss, and Optimizer
    model = Model(num_classes=num_classes, pretrained=False).to(DEVICE)
    model.freeze_backbone(True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0

        # Training Progress Bar
        train_pbar = tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [Train]", unit="batch"
        )

        for images, labels in train_pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # Update bar with live loss
            train_pbar.set_postfix(loss=f"{loss.item():.4f}")

        # 5. Validation Logic
        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0

        # Validation Progress Bar (leave=False hides it after completion)
        valid_pbar = tqdm(
            valid_loader,
            desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [Valid]",
            unit="batch",
            leave=False,
        )

        with torch.no_grad():
            for images, labels in valid_pbar:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)

                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        # Final Epoch Summary
        epoch_loss = running_loss / len(train_loader)
        epoch_val_loss = val_loss / len(valid_loader)
        epoch_acc = 100 * correct / total

        print(
            f"✨ Epoch {epoch + 1} Complete: Train Loss: {epoch_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_acc:.2f}%"
        )

    # 6. Save the trained weights
    torch.save(model.state_dict(), "mobilenet_v3_exam.pth")
    print("\n✅ Training Complete. Model saved as 'mobilenet_v3_exam.pth'")


if __name__ == "__main__":
    train_model()
