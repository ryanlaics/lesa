
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
from model.binary_hbr import BinaryHBRBaseline
from utils.hilbert_encoder import HilbertEncoder

logger = logging.getLogger(__name__)

class CDFNet(nn.Module):
    """
    A lightweight Neural Network to approximate the CDF of a distribution.
    Maps input x -> [0, 1] uniformly.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid() # Ensure output is in [0, 1]
        )
    
    def forward(self, x):
        return self.net(x)

class NeuralHBR(BinaryHBRBaseline):
    """
    Neural HBR:
    1. Uses Neural Networks (CDFNet) to transform skewed (x, y) -> uniform (u, v).
    2. Feeds uniform (u, v) into Adaptive HBR.
    """
    def __init__(self, num_bits=30, prefix_bits=10, threshold=200):
        # Initialize HBR with unit range (0,1) since we normalize inputs
        # We don't pass hilbert here, we'll create a standard [0,1] one in fit()
        super().__init__(num_bits=num_bits, prefix_bits=prefix_bits, threshold=threshold)
        
        self.cdf_x = CDFNet()
        self.cdf_y = CDFNet()
        self.device = torch.device("cpu") # Keep on CPU for low latency inference
        
    def _train_cdf(self, model, data, epochs=2000, lr=0.01):
        """Train a CDF approximator with Early Stopping"""
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=50, factor=0.5)
        
        # Prepare Data: Sort and calculate empirical CDF
        # data is shape (N,)
        sorted_data = np.sort(data)
        N = len(data)
        target_cdf = np.arange(N, dtype=np.float32) / N
        
        # Convert to Tensor
        # Subsample if too large to speed up training
        if N > 10000:
            indices = np.random.choice(N, 10000, replace=False)
            # Important: Must sort subsampled data to maintain CDF relationship
            # Or better: sample uniformly from sorted data
            indices = np.linspace(0, N-1, 10000, dtype=int)
            x_train = torch.tensor(sorted_data[indices].reshape(-1, 1), dtype=torch.float32)
            y_train = torch.tensor(target_cdf[indices].reshape(-1, 1), dtype=torch.float32)
        else:
            x_train = torch.tensor(sorted_data.reshape(-1, 1), dtype=torch.float32)
            y_train = torch.tensor(target_cdf.reshape(-1, 1), dtype=torch.float32)
            
        best_loss = float('inf')
        patience = 100
        patience_counter = 0
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = model(x_train)
            loss = criterion(outputs, y_train)
            loss.backward()
            optimizer.step()
            scheduler.step(loss)
            
            if epoch % 100 == 0:
                logger.debug(f"Epoch {epoch}: Loss {loss.item():.6f}")
                
            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}. Best loss: {best_loss:.6f}")
                break
            
        model.eval()
        return model

    def transform(self, coords: np.ndarray) -> np.ndarray:
        """Apply Neural CDF transformation"""
        with torch.no_grad():
            x = torch.tensor(coords[:, 0:1], dtype=torch.float32)
            y = torch.tensor(coords[:, 1:2], dtype=torch.float32)
            
            u = self.cdf_x(x).numpy()
            v = self.cdf_y(y).numpy()
            
            return np.hstack([u, v])

    def fit(self, coords: np.ndarray, ids=None):
        logger.info("NeuralHBR: Training Neural CDFs...")
        
        # 1. Train CDF Networks
        self._train_cdf(self.cdf_x, coords[:, 0])
        self._train_cdf(self.cdf_y, coords[:, 1])
        
        # 2. Transform Data to Uniform Space
        uniform_coords = self.transform(coords)
        
        # 3. Create Standard Hilbert Encoder for [0, 1]
        self.hilbert = HilbertEncoder(self.num_bits, (0.0, 1.0), (0.0, 1.0))
        
        # 4. Fit Adaptive HBR on Transformed Data
        logger.info("NeuralHBR: Fitting Adaptive HBR...")
        super().fit(uniform_coords, ids)
        
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        # 1. Transform
        uniform_coords = self.transform(coords)
        
        # 2. Predict using parent HBR
        return super().predict(uniform_coords)
