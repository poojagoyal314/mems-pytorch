import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import MEMSDataset
from model import SensorCNN

def train():
    # --- Config ---
    EPOCHS = 10
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {DEVICE}")

    # --- Data ---
    dataset = MEMSDataset(num_samples=900)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

    print(f"Train samples: {train_size} | Val samples: {val_size}")

    # --- Model ---
    model = SensorCNN(num_classes=3).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Training loop ---
    for epoch in range(EPOCHS):
        # Training phase
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for signals, labels in train_loader:
            signals, labels = signals.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()          # 1. clear old gradients
            outputs = model(signals)       # 2. forward pass
            loss = criterion(outputs, labels)  # 3. compute loss
            loss.backward()                # 4. compute gradients
            optimizer.step()               # 5. update weights

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

        train_acc = 100.0 * correct / total

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for signals, labels in val_loader:
                signals, labels = signals.to(DEVICE), labels.to(DEVICE)
                outputs = model(signals)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total += labels.size(0)

        val_acc = 100.0 * val_correct / val_total

        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] "
              f"Train Loss: {train_loss/len(train_loader):.4f} "
              f"Train Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss/len(val_loader):.4f} "
              f"Val Acc: {val_acc:.1f}%")

    print("\nTraining complete.")
    #torch.save(model.state_dict(), "mems_cnn.pth")
    #print("Model saved to mems_cnn.pth") 

    import os
    save_path = "/app/models/mems_cnn.pth" if os.path.exists("/app/models") else "mems_cnn.pth"
    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train()