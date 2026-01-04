import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ImageEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, pretrained: bool = False):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        if in_channels != 3:
            backbone.conv1 = nn.Conv2d(
                in_channels,
                backbone.conv1.out_channels,
                kernel_size=backbone.conv1.kernel_size,
                stride=backbone.conv1.stride,
                padding=backbone.conv1.padding,
                bias=False,
            )
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.out_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (B, C, H, W), (B, T, C, H, W), or (B, T, G, C, H, W)
        if x.dim() == 6:
            b, t, g, c, h, w = x.shape
            x = x.reshape(b * t * g, c, h, w)
            feats = self.backbone(x).flatten(1)
            feats = feats.reshape(b, t, g, -1)
            return feats
        if x.dim() == 5:
            b, t, c, h, w = x.shape
            x = x.reshape(b * t, c, h, w)
            feats = self.backbone(x).flatten(1)
            feats = feats.reshape(b, t, 1, -1)
            return feats
        feats = self.backbone(x).flatten(1)
        return feats.unsqueeze(1).unsqueeze(1)


class WeatherEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.mean(dim=1)
        return self.net(x)


class SpatialAttentionPool(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.attn_v = nn.Linear(in_dim, hidden)
        self.attn_u = nn.Linear(in_dim, hidden)
        self.attn_w = nn.Linear(hidden, 1)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, G, D), mask: (B, G) or (B, T, G)
        v = torch.tanh(self.attn_v(x))
        u = torch.sigmoid(self.attn_u(x))
        a = self.attn_w(v * u).squeeze(-1)
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1)
            a = a.masked_fill(mask == 0, -1e9)
        w = torch.softmax(a, dim=-1)
        pooled = (w.unsqueeze(-1) * x).sum(dim=-2)
        return pooled, w


class TemporalAttentionPool(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.attn = nn.Linear(in_dim, hidden)
        self.attn_w = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, D)
        a = self.attn_w(torch.tanh(self.attn(x))).squeeze(-1)
        w = torch.softmax(a, dim=-1)
        pooled = (w.unsqueeze(-1) * x).sum(dim=1)
        return pooled, w


class CropNetFusionModel(nn.Module):
    def __init__(
        self,
        image_channels: int,
        ys_dim: int,
        yl_dim: int,
        pretrained: bool = False,
    ):
        super().__init__()
        self.image_encoder = ImageEncoder(in_channels=image_channels, pretrained=pretrained)
        self.spatial_pool = SpatialAttentionPool(self.image_encoder.out_dim)
        self.temporal_pool = TemporalAttentionPool(self.image_encoder.out_dim)
        self.ys_encoder = WeatherEncoder(ys_dim)
        self.yl_encoder = WeatherEncoder(yl_dim)
        fused_dim = self.image_encoder.out_dim + 128 + 128
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        ys: torch.Tensor,
        yl: torch.Tensor,
        return_attn: bool = False,
        grid_mask: torch.Tensor | None = None,
    ):
        img_feat = self.image_encoder(x)
        img_feat, spatial_w = self.spatial_pool(img_feat, mask=grid_mask)
        img_feat, temporal_w = self.temporal_pool(img_feat)
        ys_feat = self.ys_encoder(ys)
        yl_feat = self.yl_encoder(yl)
        fused = torch.cat([img_feat, ys_feat, yl_feat], dim=1)
        preds = self.head(fused).squeeze(-1)
        if return_attn:
            return preds, spatial_w, temporal_w
        return preds
