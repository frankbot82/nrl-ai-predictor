import torch
import torch.nn as nn

class NRLNet(nn.Module):
    def __init__(self, input_size):
        super(NRLNet, self).__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.classifier = nn.Linear(64, 3) # Home Win, Away Win, Draw
        self.regressor = nn.Linear(64, 1)  # Total Score Prediction
        
    def forward(self, x):
        shared_out = self.shared(x)
        return self.classifier(shared_out), self.regressor(shared_out)
