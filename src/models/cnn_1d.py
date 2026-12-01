"""
1D Convolutional Neural Network (CNN) for DNA Sequence Pathogenicity Prediction.
Scans 101 bp sequence windows across one-hot channels (Ref + Alt + Delta) to detect
disrupted regulatory motifs and splice sites.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Prevent PyTorch OpenMP thread deadlock in Jupyter notebooks on macOS
torch.set_num_threads(1)


class DNAConv1DNet(nn.Module):
    """
    1D CNN Architecture for variant effect prediction:
    - Input: 12 channels (4 Ref + 4 Alt + 4 Delta [Alt - Ref])
    - Conv1D (kernel=7, 32 filters): scans 7-bp local motifs
    - BatchNorm1D + MaxPool1D + Dropout: regularizes and downsamples
    - Conv1D (kernel=5, 16 filters): captures broader motif combinations
    - AdaptiveMaxPool1D: takes highest motif activation across the 101 bp window
    - Dual-head: concatenates pooled conv features with exact center mutation site features (pos 50)
    - Fully connected layers + Sigmoid output
    """

    def __init__(self, in_channels=12, seq_len=101):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=32, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.dropout1 = nn.Dropout(0.2)

        self.conv2 = nn.Conv1d(in_channels=32, out_channels=16, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(16)
        self.global_pool = nn.AdaptiveMaxPool1d(output_size=1)
        self.dropout2 = nn.Dropout(0.2)

        # 16 from global pool + 12 from exact center mutation features at pos 50
        self.fc1 = nn.Linear(16 + in_channels, 32)
        self.fc2 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (batch, 101, 12)
        center_feats = x[:, 50, :]
        x_conv = x.transpose(1, 2)  # (batch, 12, 101)
        c1 = self.dropout1(self.pool1(self.relu(self.bn1(self.conv1(x_conv)))))
        c2 = self.dropout2(self.relu(self.bn2(self.conv2(c1))))
        pooled = self.global_pool(c2).squeeze(-1)  # (batch, 16)

        combined = torch.cat([pooled, center_feats], dim=1)
        h = self.relu(self.fc1(combined))
        out = self.sigmoid(self.fc2(h)).squeeze(-1)
        return out


class VariantCNN1D:
    """
    Scikit-learn compatible wrapper for training and evaluating the enhanced 1D CNN.
    """

    def __init__(self, epochs=8, batch_size=64, lr=0.003, random_state=42, verbose=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        self.verbose = verbose
        torch.manual_seed(random_state)
        self.net = DNAConv1DNet(in_channels=12, seq_len=101)

    def _prepare_inputs(self, X):
        # If X is 8 channels, append 4 delta channels: Alt - Ref
        if X.shape[-1] == 8:
            X_diff = X[:, :, 4:8] - X[:, :, 0:4]
            return np.concatenate([X, X_diff], axis=-1)
        return X

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_in = self._prepare_inputs(X)
        X_t = torch.tensor(X_in, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)

        dataset = TensorDataset(X_t, y_t)
        g = torch.Generator()
        g.manual_seed(self.random_state)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=g)

        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.BCELoss()

        self.net.train()
        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                preds = self.net(batch_x)
                loss = criterion(preds, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch_x)

            if self.verbose:
                avg_loss = total_loss / len(X_t)
                print(f"  [Epoch {epoch:2d}/{self.epochs}] Training Loss: {avg_loss:.4f}", flush=True)

        return self

    def predict_proba(self, X):
        X_in = self._prepare_inputs(X)
        self.net.eval()
        with torch.no_grad():
            X_t = torch.tensor(X_in, dtype=torch.float32)
            prob1 = self.net(X_t).numpy().reshape(-1, 1)
            prob0 = 1.0 - prob1
            return np.hstack([prob0, prob1])

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)
