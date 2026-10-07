"""CGE encoder, decoder and reconstruction objective."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class MixedGlobalPool2d(nn.Module):
    """Blend average and max pooling to retain stronger spatial cues."""

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        coarse = F.adaptive_avg_pool2d(x, 2)
        coarse_center = coarse.mean(dim=(-2, -1), keepdim=True)
        coarse_var = torch.sqrt(torch.mean((coarse - coarse_center) ** 2, dim=(-2, -1), keepdim=True) + 1e-9)
        return 0.4 * avg + 0.4 * mx + 0.2 * coarse_var

class LightShapeAutoencoder64(nn.Module):
    """
    Compact 64x64 shape autoencoder.
    
    Args:
        latent_dim: Latent dimension; default is 64.
        base_channels: Base channel count; default is 32.
        dropout_rate: Dropout probability; default is 0.1.
    """
    
    def __init__(self, latent_dim=64, base_channels=32, dropout_rate=0.1):
        super().__init__()
        
        self.latent_dim = latent_dim
        
        # Encoder: 64x64 -> latent vector.
        self.encoder = nn.Sequential(
            # 64×64 -> 32×32
            nn.Conv2d(1, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),
            
            # 32×32 -> 16×16
            nn.Conv2d(base_channels, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),
            
            # 16×16 -> 8×8
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Mixed pooling keeps global responses and coarse layout variance.
            MixedGlobalPool2d(),
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(base_channels * 4, latent_dim)
        )
        
        # Decoder: latent vector -> 64x64.
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, base_channels * 4 * 8 * 8),
            nn.Unflatten(1, (base_channels * 4, 8, 8)),
            
            # 8×8 -> 16×16
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.1, inplace=True),
            
            # 16×16 -> 32×32
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1),
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(0.1, inplace=True),
            
            # 32×32 -> 64×64
            nn.ConvTranspose2d(base_channels, 1, 4, 2, 1),
            nn.Sigmoid()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, a=0.1, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def encode(self, x):
        """Encode input images to latent vectors."""
        return self.encoder(x)
    
    def decode(self, z):
        """Decode latent vectors to images."""
        return self.decoder(z)
    
    def forward(self, x):
        """Run a forward pass.
        
        Args:
            x: Input images with shape (batch_size, 1, 64, 64).
            
        Returns:
            recon_x: Reconstructed images with shape (batch_size, 1, 64, 64).
            z: Latent vectors with shape (batch_size, latent_dim).
        """
        z = self.encode(x)
        recon_x = self.decode(z)
        return recon_x, z

class ShapeAutoencoderLoss(nn.Module):
    """
    Reconstruction loss for shape autoencoders.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, recon_x, x):
        """
        Compute reconstruction loss.
        
        Args:
            recon_x: Reconstructed images with shape (batch_size, 1, 64, 64).
            x: Original images with shape (batch_size, 1, 64, 64).
        
        Returns:
            MSE reconstruction loss.
        """
        return F.mse_loss(recon_x, x, reduction='mean')

def create_shape_autoencoder(latent_dim=64, base_channels=32, dropout_rate=0.1):
    """
    Create a shape autoencoder model.
    
    Args:
        latent_dim: Latent dimension.
        base_channels: Base channel count.
        dropout_rate: Dropout probability.
    
    Returns:
        Shape autoencoder model.
    """
    return LightShapeAutoencoder64(
        latent_dim=latent_dim,
        base_channels=base_channels,
        dropout_rate=dropout_rate
    )
