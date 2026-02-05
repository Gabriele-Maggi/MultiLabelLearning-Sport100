import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
from model import Model  # Importing the class we made


def train_model():
    # 1. Hyperparameters
    BATCH_SIZE = 32
    NUM_EPOCHS = 10
    LEARNING_RATE = 0.001
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DATA_DIR = "exam_dataset"

    # 2. Data Preparation
    # Get the recommended transforms from our model class
    # Temp instance to get transforms
    model_instance = Model(num_classes=100)
    transform = model_instance.get_preprocessing()

    train_dataset = datasets.ImageFolder(
        root=f"{DATA_DIR}/train", transform=transform)
    valid_dataset = datasets.ImageFolder(
        root=f"{DATA_DIR}/valid", transform=transform)
    test_dataset = datasets.ImageFolder(
        root=f"{DATA_DIR}/test", transform=transform)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(
        valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(train_dataset.classes)
    print(f"Detected Classes: {train_dataset.class_to_idx}")

    # 3. Model, Loss, and Optimizer
    model = Model(num_classes=num_classes, pretrained=False).to(DEVICE)

    # Optional: If you want to freeze the backbone to start
    model.freeze_backbone(True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # 5. Validation Logic
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        print(
            f"Epoch [{epoch+1}/{NUM_EPOCHS}] - Loss: {running_loss/len(train_loader):.4f} - Val Acc: {100 * correct / total:.2f}%")

    # 6. Save the trained weights
    torch.save(model.state_dict(), "mobilenet_v3_exam.pth")
    print("Training Complete. Model saved.")


if __name__ == "__main__":
    train_model()
