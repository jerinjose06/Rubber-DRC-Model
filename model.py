"""
model.py  -  DRCPredictor  (v3 - Multi-Branch)
================================================================
Architecture:
  Branch 1 (CNN)     : EfficientNet-B0 + SE-Attention  -> 1280 features
  Branch 2 (Color)   : Physics-inspired colour stats   ->   32 features
                         * color distribution (per-channel mean/std)
                         * opacity proxy  (fraction of bright pixels)
                         * surface reflections  (specular highlight fraction)
                         * rubber chromaticity  (R-G, G-B ratio)
  Branch 3 (Texture) : Multi-scale gradient analysis   ->   32 features
                         * texture patterns  (gradient magnitude @ 3 scales)
                         * thickness cues    (local patch variance)
                         * shape & spread    (gradient centroid + spread)
                         * sharpness/wetness (Laplacian variance)

  Fusion head: Linear(1344, 256) -> BN -> GELU -> Dropout ->
               Linear(256,  64) -> BN -> GELU -> Dropout ->
               Linear(64,    1) -> Sigmoid  -> [0, 1]

Denormalise: output * (label_max - label_min) + label_min
================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ----------------------------------------------------------------
# Squeeze-and-Excitation channel attention
# ----------------------------------------------------------------
class ChannelAttention(nn.Module):
    """SE-Net style channel attention.
    Learns which feature channels are most informative for DRC.
    """
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        mid = max(in_channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        scale   = self.sigmoid(avg_out + max_out).unsqueeze(-1).unsqueeze(-1)
        return x * scale


# ----------------------------------------------------------------
# Color Feature Extractor
# ----------------------------------------------------------------
class ColorFeatureExtractor(nn.Module):
    """
    Extracts hand-crafted colour statistics from de-normalised [0,1] images.

    DRC (Dry Rubber Content) correlates with:
      - Colour distribution : rubber latex colour shifts with concentration
      - Opacity             : higher DRC -> more opaque / less translucent
      - Surface reflections : specular highlights indicate wet/dry surface
      - Chromaticity        : specific R-G-B ratios linked to DRC level

    Input : (B, 3, H, W) in [0,1] (de-normalised)
    Output: (B, out_dim)
    """
    _N_RAW = 13   # total hand-crafted scalar features

    def __init__(self, out_dim: int = 32):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(self._N_RAW, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(64, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        flat = x.view(B, C, -1)                   # (B, 3, H*W)

        # Per-channel mean & std (6 values) -- colour distribution
        ch_mean = flat.mean(dim=2)                 # (B, 3)
        ch_std  = flat.std(dim=2)                  # (B, 3)

        # Luminance channel
        gray = (0.299 * x[:, 0] +
                0.587 * x[:, 1] +
                0.114 * x[:, 2]).view(B, -1)       # (B, H*W)
        g_mean = gray.mean(dim=1, keepdim=True)    # (B, 1)
        g_std  = gray.std(dim=1, keepdim=True)     # (B, 1)

        # Chromaticity ratios -- rubber-specific hue discrimination (2 values)
        r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
        rg_ratio = ((r - g) / (r + g + 1e-6)).mean(dim=1, keepdim=True)
        gb_ratio = ((g - b) / (g + b + 1e-6)).mean(dim=1, keepdim=True)

        # Opacity proxy: fraction of pixels above mean brightness (1 value)
        # Higher DRC -> more opaque -> more pixels above mean
        opacity  = (gray > g_mean).float().mean(dim=1, keepdim=True)

        # Specular reflection proxy: very bright pixels (1 value)
        # Wet surfaces (lower DRC) have more specular highlights
        specular = (gray > 0.85).float().mean(dim=1, keepdim=True)

        # Brightness skewness sign (1 value) -- distributional asymmetry
        skew_sign = ((gray - g_mean) ** 3).mean(dim=1, keepdim=True).sign()

        # Concatenate -> (B, 13)
        feats = torch.cat([
            ch_mean, ch_std,            # 6
            g_mean,  g_std,             # 2
            rg_ratio, gb_ratio,         # 2
            opacity, specular, skew_sign  # 3
        ], dim=1)

        return self.proj(feats)         # (B, out_dim)


# ----------------------------------------------------------------
# Texture Feature Extractor
# ----------------------------------------------------------------
class TextureFeatureExtractor(nn.Module):
    """
    Multi-scale gradient and local-variance analysis.

    DRC correlates with:
      - Texture patterns  : rubber surface roughness (gradient magnitude)
      - Thickness cues    : thicker latex -> larger local intensity variance
      - Shape & spread    : spatial distribution of edges (centroid & spread)
      - Sharpness/wetness : Laplacian variance captures focus and surface state

    Input : (B, 3, H, W) in [0,1] (de-normalised)
    Output: (B, out_dim)
    """
    _N_RAW = 21   # 3 scales * 4 gradient stats + 4 local-var + 1 laplacian + 4 centroid

    def __init__(self, out_dim: int = 32):
        super().__init__()
        # Fixed convolution kernels -- registered as buffers so they
        # automatically move to the correct device and are not learnable.
        self.register_buffer('sobel_x',
            torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                         dtype=torch.float32).view(1, 1, 3, 3))
        self.register_buffer('sobel_y',
            torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                         dtype=torch.float32).view(1, 1, 3, 3))
        self.register_buffer('lap_kernel',
            torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                         dtype=torch.float32).view(1, 1, 3, 3))

        self.pool2 = nn.AvgPool2d(2, 2)
        self.pool4 = nn.AvgPool2d(4, 4)

        self.proj = nn.Sequential(
            nn.Linear(self._N_RAW, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(64, out_dim),
            nn.ReLU(inplace=True),
        )

    def _grad_stats(self, gray: torch.Tensor) -> torch.Tensor:
        """
        Compute 4 gradient statistics from a (B, 1, H, W) grayscale image.
        Returns (B, 4): [mean, std, max, edge_density]
        """
        B    = gray.shape[0]
        sx   = self.sobel_x.to(gray.dtype)
        sy   = self.sobel_y.to(gray.dtype)
        Gx   = F.conv2d(gray, sx, padding=1)
        Gy   = F.conv2d(gray, sy, padding=1)
        G    = torch.sqrt(Gx**2 + Gy**2 + 1e-8).view(B, -1)   # (B, N)
        gm   = G.mean(dim=1, keepdim=True)
        return torch.cat([
            gm,
            G.std(dim=1,  keepdim=True),
            G.max(dim=1).values.unsqueeze(1),
            (G > gm).float().mean(dim=1, keepdim=True),   # edge density
        ], dim=1)   # (B, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B    = x.shape[0]
        # Grayscale (B, 1, H, W)
        gray = (0.299 * x[:, 0:1] +
                0.587 * x[:, 1:2] +
                0.114 * x[:, 2:3])

        # Multi-scale gradient statistics (3 scales x 4 stats = 12 values)
        gs1  = self._grad_stats(gray)
        gs2  = self._grad_stats(self.pool2(gray))
        gs4  = self._grad_stats(self.pool4(gray))

        # Local patch variance -- thickness cues (4 values)
        # Var(x) = E[x^2] - E[x]^2  using AvgPool
        k    = 8
        lv   = (F.avg_pool2d(gray**2, k, stride=k) -
                F.avg_pool2d(gray,    k, stride=k)**2).clamp(0).view(B, -1)
        lv_stats = torch.cat([
            lv.mean(dim=1, keepdim=True),
            lv.max(dim=1).values.unsqueeze(1),
            lv.std(dim=1,  keepdim=True),
            (lv > 0.005).float().mean(dim=1, keepdim=True),  # textured-patch fraction
        ], dim=1)   # (B, 4)

        # Laplacian variance -- sharpness / surface state (1 value)
        lap_r   = F.conv2d(gray, self.lap_kernel.to(gray.dtype), padding=1).view(B, -1)
        lap_var = lap_r.var(dim=1, keepdim=True)   # (B, 1)

        # Gradient centroid & spatial spread -- shape & spread (4 values)
        dtype = gray.dtype
        Gx_f  = F.conv2d(gray, self.sobel_x.to(dtype), padding=1)
        Gy_f  = F.conv2d(gray, self.sobel_y.to(dtype), padding=1)
        G_map = torch.sqrt(Gx_f**2 + Gy_f**2 + 1e-8)       # (B, 1, H, W)

        H, W  = G_map.shape[2], G_map.shape[3]
        yy    = torch.linspace(0, 1, H, device=x.device, dtype=dtype).view(1, 1, H, 1)
        xx    = torch.linspace(0, 1, W, device=x.device, dtype=dtype).view(1, 1, 1, W)
        total = G_map.sum(dim=[2, 3], keepdim=True).clamp(1e-8)  # (B, 1, 1, 1)

        cx = (G_map * xx).sum(dim=[2, 3]) / total.squeeze(-1).squeeze(-1)  # (B, 1)
        cy = (G_map * yy).sum(dim=[2, 3]) / total.squeeze(-1).squeeze(-1)  # (B, 1)
        sx = ((G_map * (xx - cx.view(B, 1, 1, 1))**2).sum(dim=[2, 3]) /
               total.squeeze(-1).squeeze(-1)).sqrt()   # (B, 1)
        sy = ((G_map * (yy - cy.view(B, 1, 1, 1))**2).sum(dim=[2, 3]) /
               total.squeeze(-1).squeeze(-1)).sqrt()   # (B, 1)
        centroid = torch.cat([cx, cy, sx, sy], dim=1)  # (B, 4)

        # Combine: 12 + 4 + 1 + 4 = 21
        feats = torch.cat([gs1, gs2, gs4, lv_stats, lap_var, centroid], dim=1)
        return self.proj(feats)   # (B, out_dim)


# ----------------------------------------------------------------
# DRCPredictor -- full multi-branch model
# ----------------------------------------------------------------
class DRCPredictor(nn.Module):
    """
    Multi-branch DRC regressor.

    Three complementary information streams are fused:
      1. CNN features     - high-level learned visual representations
      2. Colour features  - physics-guided opacity/distribution stats
      3. Texture features - gradient-based texture & structural stats

    Output: scalar in [0, 1] (normalised DRC).
    Denormalise: output * (label_max - label_min) + label_min
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.3, backbone_type: str = "efficientnet_b0"):
        super().__init__()

        self.backbone_type = backbone_type

        # -- CNN backbone --------------------------------
        if backbone_type == "efficientnet_b0":
            weights        = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            backbone       = models.efficientnet_b0(weights=weights)
            self.features  = backbone.features       # (B, 1280, 7, 7) for 224x224
            cnn_dim        = 1280
        elif backbone_type == "mobilenet_v3_small":
            weights        = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            backbone       = models.mobilenet_v3_small(weights=weights)
            self.features  = backbone.features       # (B, 576, 7, 7) for 224x224
            cnn_dim        = 576
        else:
            raise ValueError(f"Unsupported backbone_type: {backbone_type}")

        self.avg_pool  = nn.AdaptiveAvgPool2d(1)
        self.attention = ChannelAttention(cnn_dim)

        # -- Domain-specific branches --------------------------------------
        color_dim   = 32
        texture_dim = 32
        self.color_extractor   = ColorFeatureExtractor(out_dim=color_dim)
        self.texture_extractor = TextureFeatureExtractor(out_dim=texture_dim)

        # De-normalisation constants for domain branches (not learnable)
        self.register_buffer('img_mean',
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('img_std',
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # -- Fusion regression head ----------------------------------------
        fusion_dim = cnn_dim + color_dim + texture_dim   # 1344

        self.regressor = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout / 2),

            nn.Linear(64, 1),
            nn.Sigmoid(),          # normalised output in (0, 1)
        )

        # Kaiming init for all Linear layers in the head
        for m in self.regressor.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # -- CNN branch (ImageNet-normalised input) -------------------------
        cnn = self.avg_pool(
                self.attention(self.features(x))
              ).flatten(1)                                   # (B, 1280)

        # -- De-normalise to [0,1] for domain branches ---------------------
        x_raw = (x * self.img_std.to(x.dtype) +
                 self.img_mean.to(x.dtype)).clamp(0, 1)     # (B, 3, H, W)

        colour  = self.color_extractor(x_raw)               # (B,  32)
        texture = self.texture_extractor(x_raw)             # (B,  32)

        # -- Fuse all branches & regress -----------------------------------
        fused = torch.cat([cnn, colour, texture], dim=1)   # (B, 1344)
        return self.regressor(fused)                        # (B,   1)
