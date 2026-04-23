import torch
import torch.nn as nn

class SensorCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        
        # Feature extractor — reads patterns from raw signal
        self.features = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),      # 1000 → 500
            
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),      # 500 → 250
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),      # 250 → 125
        )
        
        # Classifier — maps features to class predictions
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 125, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    model = SensorCNN(num_classes=3)
    print(model)
    
    # Test with a dummy batch — 8 samples, 1 channel, 1000 timepoints
    dummy_input = torch.randn(8, 1, 1000)
    output = model(dummy_input)
    print(f"\nInput shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output (raw logits):\n{output}")