import torch
from torch.utils.data import Dataset
import numpy as np

class MEMSDataset(Dataset):
    """
    Simulated MEMS vibration dataset.
    3 classes:
        0 — normal operation (low amplitude sine)
        1 — imbalance fault (higher amplitude)
        2 — bearing fault (high frequency + noise)
    """
    def __init__(self, num_samples=900, signal_length=1000, fs=1000):
        self.signal_length = signal_length
        self.fs = fs
        self.data = []
        self.labels = []

        np.random.seed(42)
        samples_per_class = num_samples // 3

        for _ in range(samples_per_class):
            # Class 0 — normal
            t = np.linspace(0, 1, signal_length)
            s = 0.5 * np.sin(2 * np.pi * 10 * t) + 0.1 * np.random.randn(signal_length)
            self.data.append(s)
            self.labels.append(0)

            # Class 1 — imbalance fault
            s = 1.5 * np.sin(2 * np.pi * 10 * t) + 0.3 * np.random.randn(signal_length)
            self.data.append(s)
            self.labels.append(1)

            # Class 2 — bearing fault
            s = (0.5 * np.sin(2 * np.pi * 10 * t) +
                 0.8 * np.sin(2 * np.pi * 150 * t) +
                 0.5 * np.random.randn(signal_length))
            self.data.append(s)
            self.labels.append(2)

        self.data = torch.tensor(
            np.array(self.data), dtype=torch.float32
        ).unsqueeze(1)  # shape: [N, 1, 1000] — adds channel dimension
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


if __name__ == "__main__":
    dataset = MEMSDataset()
    print(f"Dataset size: {len(dataset)}")
    
    sample, label = dataset[0]
    print(f"Sample shape: {sample.shape}")
    print(f"Label: {label.item()} (0=normal, 1=imbalance, 2=bearing fault)")
    
    classes = ['normal', 'imbalance', 'bearing fault']
    for i in range(3):
        _, l = dataset[i*300]
        print(f"Sample {i*300}: class = {classes[l.item()]}")