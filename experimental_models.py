"""
experimental_models.py
---------------------
Experimental architecture variants for the ablation study.

    AttentionUNet
    EfficientNetBiLSTM
    EfficientNetTransformer
    CalibratedEfficientNetEnsemble

These are the active experimental models used by experimental_runner.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm
import importlib

import config as config


# ---------------------------------------------------------------------------
# U-Net front end (self-supervised enhancement, no segmentation masks needed)
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetLite(nn.Module):
    """Small U-Net used as a learned enhancement / denoising front end.
    Trained with a reconstruction loss (no ground-truth masks required)."""

    def __init__(self, in_ch=1, out_ch=1, base=16):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base * 4, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)

        self.out_conv = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return torch.tanh(self.out_conv(d1))  # matches Normalize(mean=.5,std=.5) range


class AttentionGate(nn.Module):
    def __init__(self, skip_channels, gate_channels, inter_channels):
        super().__init__()
        self.theta = nn.Conv2d(skip_channels, inter_channels, 2, stride=2, bias=False)
        self.phi = nn.Conv2d(gate_channels, inter_channels, 1, bias=True)
        self.psi = nn.Conv2d(inter_channels, 1, 1, bias=True)
        self.norm = nn.BatchNorm2d(inter_channels)

    def forward(self, skip, gate):
        attention = self.theta(skip) + self.phi(gate)
        attention = F.relu(self.norm(attention), inplace=True)
        attention = torch.sigmoid(self.psi(attention))
        attention = F.interpolate(attention, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return skip * attention


class AttentionUNet(nn.Module):
    """Attention-gated U-Net implementing Change 1 from DESIGN_CHANGES.md."""

    def __init__(self, in_ch=1, out_ch=1, base=16):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.gate3 = AttentionGate(base * 4, base * 8, base * 2)
        self.gate2 = AttentionGate(base * 2, base * 4, base)
        self.gate1 = AttentionGate(base, base * 2, max(base // 2, 1))
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.dec1 = ConvBlock(base * 2, base)
        self.out_conv = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bottleneck = self.bottleneck(self.pool(e3))

        d3 = self.up3(bottleneck)
        d3 = self.dec3(torch.cat([d3, self.gate3(e3, bottleneck)], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, self.gate2(e2, d3)], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, self.gate1(e1, d2)], dim=1))
        return torch.tanh(self.out_conv(d1))


# ---------------------------------------------------------------------------
# CNN backbones (feature-map output, no global pooling / fc yet)
# ---------------------------------------------------------------------------
class TinyCNN(nn.Module):
    """Small from-scratch CNN -- fast, no pretrained weights required."""

    def __init__(self, in_ch=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.out_channels = 256

    def forward(self, x):
        return self.net(x)  # (B, 256, H/8, W/8)


def _adapt_first_conv(conv: nn.Conv2d, new_in_ch: int) -> nn.Conv2d:
    """Return a new Conv2d with new_in_ch input channels, initialised by
    averaging the pretrained weights across the original input channels."""
    new_conv = nn.Conv2d(
        new_in_ch, conv.out_channels, kernel_size=conv.kernel_size,
        stride=conv.stride, padding=conv.padding, bias=(conv.bias is not None),
    )
    with torch.no_grad():
        avg_w = conv.weight.mean(dim=1, keepdim=True)          # (out,1,k,k)
        new_conv.weight.copy_(avg_w.repeat(1, new_in_ch, 1, 1) / new_in_ch * conv.in_channels)
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


class ResNet18Backbone(nn.Module):
    def __init__(self, in_ch=2, pretrained=True):
        super().__init__()
        weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
        net = tvm.resnet18(weights=weights)
        net.conv1 = _adapt_first_conv(net.conv1, in_ch)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4
        self.out_channels = 512

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x  # (B, 512, H/32, W/32)


class DenseNet121Backbone(nn.Module):
    def __init__(self, in_ch=2, pretrained=True):
        super().__init__()
        weights = tvm.DenseNet121_Weights.DEFAULT if pretrained else None
        net = tvm.densenet121(weights=weights)
        net.features.conv0 = _adapt_first_conv(net.features.conv0, in_ch)
        self.features = net.features
        self.out_channels = 1024

    def forward(self, x):
        x = self.features(x)
        return F.relu(x, inplace=True)  # (B, 1024, H/32, W/32)


def build_backbone(name: str, in_ch: int = 2, pretrained: bool = True):
    name = name.lower()
    if name == "efficientnet_b0":
        return EfficientNetB0FeatureExtractor(pretrained=pretrained)
    if name == "resnet18":
        return ResNet18Backbone(in_ch=in_ch, pretrained=pretrained)
    if name == "densenet121":
        return DenseNet121Backbone(in_ch=in_ch, pretrained=pretrained)
    raise ValueError(f"Unknown backbone {name!r}. Choose from efficientnet_b0/resnet18/densenet121.")


# ---------------------------------------------------------------------------
# Attention-pooled BiLSTM (contextual dependencies across the scan width)
# ---------------------------------------------------------------------------
class AttentionBiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=config.LSTM_HIDDEN_SIZE, num_layers=config.LSTM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=True,
        )
        self.attn = nn.Linear(hidden_size * 2, 1)
        self.out_dim = hidden_size * 2

    def forward(self, seq):  # seq: (B, T, C)
        lstm_out, _ = self.lstm(seq)                     # (B, T, 2H)
        attn_scores = self.attn(lstm_out).squeeze(-1)     # (B, T)
        attn_weights = torch.softmax(attn_scores, dim=1)  # (B, T)
        context = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)  # (B, 2H)
        return context


class BiLSTMHead(nn.Module):
    """BiLSTM sequence head implementing the LSTM side of Change 3."""

    def __init__(self, input_size, hidden_size=config.LSTM_HIDDEN_SIZE, num_layers=config.LSTM_LAYERS):
        super().__init__()
        self.head = AttentionBiLSTM(input_size, hidden_size, num_layers)
        self.out_dim = self.head.out_dim

    def forward(self, seq):
        return self.head(seq)


class SelfAttentionHead(nn.Module):
    """Lightweight self-attention sequence head implementing Change 3."""

    def __init__(self, input_size, num_heads=4, layers=1, dropout=0.1):
        super().__init__()
        if input_size % num_heads:
            num_heads = 1
        layer = nn.TransformerEncoderLayer(
            d_model=input_size, nhead=num_heads, dim_feedforward=input_size * 2,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(input_size)
        self.out_dim = input_size

    def forward(self, seq):
        return self.norm(self.encoder(seq)).mean(dim=1)


class CrossAttentionFusion(nn.Module):
    """Cross-attention feature fusion implementing Change 2 for two modalities."""

    def __init__(self, channels_a, channels_b, embed_dim=128, num_heads=4):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.project_a = nn.Conv2d(channels_a, embed_dim, 1)
        self.project_b = nn.Conv2d(channels_b, embed_dim, 1)
        self.a_to_b = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.b_to_a = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, stream_a, stream_b):
        if stream_a.shape[-2:] != stream_b.shape[-2:]:
            raise ValueError("CrossAttentionFusion requires matching spatial dimensions")
        a = self.project_a(stream_a).flatten(2).transpose(1, 2)
        b = self.project_b(stream_b).flatten(2).transpose(1, 2)
        a_context, _ = self.a_to_b(a, b, b)
        b_context, _ = self.b_to_a(b, a, a)
        fused = self.norm(a + a_context + b + b_context)
        height, width = stream_a.shape[-2:]
        return fused.transpose(1, 2).reshape(stream_a.shape[0], -1, height, width)


class CalibratedEnsembleHead(nn.Module):
    """Temperature scaling and confidence output implementing Change 4."""

    def __init__(self, initial_temperature=1.0):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.tensor(float(initial_temperature)).log())

    @property
    def temperature(self):
        return self.log_temperature.exp().clamp_min(1e-4)

    def forward(self, member_logits):
        calibrated = torch.sigmoid(member_logits / self.temperature)
        probability = calibrated.mean(dim=0)
        confidence = 1.0 - calibrated.std(dim=0, unbiased=False)
        return probability, confidence

    def fit(self, member_logits, labels, max_iter=50):
        criterion = nn.BCELoss()
        optimizer = torch.optim.LBFGS([self.log_temperature], max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            probabilities = torch.sigmoid(member_logits / self.temperature).mean(dim=0)
            loss = criterion(probabilities, labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature.detach()


# ---------------------------------------------------------------------------
# Full hybrid model: U-Net -> CNN -> BiLSTM(attention) -> classifier head
# ---------------------------------------------------------------------------
class ExperimentalHybridNet(nn.Module):
    """Opt-in hybrid model used by experimental_runner.py for Changes 1 and 3."""

    def __init__(self, num_labels, backbone="efficientnet_b0", segmentation="original",
                 sequence="lstm", pretrained=True):
        super().__init__()
        if segmentation not in {"original", "attention"}:
            raise ValueError("segmentation must be 'original' or 'attention'")
        if sequence not in {"lstm", "self_attention"}:
            raise ValueError("sequence must be 'lstm' or 'self_attention'")
        self.unet = UNetLite(in_ch=1, out_ch=1) if segmentation == "original" else AttentionUNet()
        self.backbone = build_backbone(backbone, in_ch=2, pretrained=pretrained)
        if sequence == "lstm":
            self.sequence_head = BiLSTMHead(self.backbone.out_channels)
        else:
            self.sequence_head = SelfAttentionHead(self.backbone.out_channels)
        self.classifier = nn.Linear(self.sequence_head.out_dim, num_labels)

    def forward(self, x):
        recon = self.unet(x)
        fused = torch.cat([x, recon], dim=1)
        features = self.backbone(fused)
        pooled = F.adaptive_avg_pool2d(features, (1, features.shape[-1]))
        sequence = pooled.squeeze(2).permute(0, 2, 1)
        logits = self.classifier(self.sequence_head(sequence))
        return logits, recon


class EfficientNetB0FeatureExtractor(nn.Module):
    """Exact ImageNet-pretrained timm EfficientNet-B0 feature extractor."""

    def __init__(self, pretrained=True):
        super().__init__()
        try:
            timm = importlib.import_module("timm")
        except ImportError as error:
            raise ImportError(
                "EfficientNetB0FeatureExtractor requires a working timm/torchvision installation. "
                "Repair the environment, then retry."
            ) from error
        self.model = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        self.out_channels = self.model.num_features

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] == 2:
            x = torch.cat([x, x[:, :1]], dim=1)
        return self.model.forward_features(x)


class ExactBiLSTMHead(nn.Module):
    """Exact bidirectional LSTM sequence option for the new model."""

    def __init__(self, input_size, hidden_size=128, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.out_dim = hidden_size * 2

    def forward(self, sequence):
        outputs, _ = self.lstm(sequence)
        return outputs.mean(dim=1)


class TransformerSequenceHead(nn.Module):
    """Two-to-four-layer TransformerEncoder sequence option for the new model."""

    def __init__(self, input_size, num_layers=2, num_heads=4, dropout=0.1):
        super().__init__()
        if not 2 <= num_layers <= 4:
            raise ValueError("num_layers must be between 2 and 4")
        if not 4 <= num_heads <= 8 or input_size % num_heads:
            raise ValueError("num_heads must be between 4 and 8 and divide input_size")
        layer = nn.TransformerEncoderLayer(
            d_model=input_size,
            nhead=num_heads,
            dim_feedforward=input_size * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(input_size)
        self.out_dim = input_size

    def forward(self, sequence):
        return self.norm(self.encoder(sequence)).mean(dim=1)


class ExactCrossAttentionFusion(nn.Module):
    """Exact two-stream cross-attention fusion using reciprocal query/key/value."""

    def __init__(self, channels_a, channels_b, embed_dim=128, num_heads=4):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.project_a = nn.Linear(channels_a, embed_dim)
        self.project_b = nn.Linear(channels_b, embed_dim)
        self.a_queries_b = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.b_queries_a = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.out_dim = embed_dim

    def forward(self, sequence_a, sequence_b):
        stream_a = self.project_a(sequence_a)
        stream_b = self.project_b(sequence_b)
        attended_a, _ = self.a_queries_b(stream_a, stream_b, stream_b)
        attended_b, _ = self.b_queries_a(stream_b, stream_a, stream_a)
        return torch.cat([attended_a, attended_b], dim=1)


class TemperatureScaling(nn.Module):
    """One-scalar Guo et al. temperature scaling fitted with LBFGS on NLL."""

    def __init__(self, initial_temperature=1.0):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.tensor(float(initial_temperature)).log())

    @property
    def temperature(self):
        return self.log_temperature.exp().clamp_min(1e-4)

    def forward(self, logits):
        ensemble_logits = logits.mean(dim=0) if logits.ndim == 3 else logits
        return ensemble_logits / self.temperature

    def fit(self, logits, labels, max_iter=50):
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS(
            [self.log_temperature], max_iter=max_iter, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            loss = criterion(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature.detach()


class EfficientNetHybridNet(nn.Module):
    """Attention U-Net plus exact EfficientNet-B0 and configurable sequence head."""

    def __init__(self, num_labels, sequence="lstm", pretrained=True,
                 lstm_layers=1, transformer_layers=2, transformer_heads=4):
        super().__init__()
        self.segmenter = AttentionUNet(in_ch=1, out_ch=1)
        self.feature_extractor = EfficientNetB0FeatureExtractor(pretrained=pretrained)
        if sequence == "lstm":
            self.sequence_head = ExactBiLSTMHead(
                self.feature_extractor.out_channels, num_layers=lstm_layers
            )
        elif sequence == "transformer":
            self.sequence_head = TransformerSequenceHead(
                self.feature_extractor.out_channels,
                num_layers=transformer_layers,
                num_heads=transformer_heads,
            )
        else:
            raise ValueError("sequence must be 'lstm' or 'transformer'")
        self.classifier = nn.Linear(self.sequence_head.out_dim, num_labels)

    def forward(self, x):
        reconstruction = self.segmenter(x)
        feature_map = self.feature_extractor(torch.cat([x, reconstruction], dim=1))
        sequence = feature_map.flatten(2).transpose(1, 2)
        logits = self.classifier(self.sequence_head(sequence))
        return logits, reconstruction


class EfficientNetGradCAM:
    """Grad-CAM for EfficientNet-B0 using forward and backward hooks."""

    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        target = [module for module in model.feature_extractor.model.modules() if isinstance(module, nn.Conv2d)][-1]
        self.forward_handle = target.register_forward_hook(self._save_activations)
        self.backward_handle = target.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module, _inputs, output):
        self.activations = output

    def _save_gradients(self, _module, _grad_inputs, grad_outputs):
        self.gradients = grad_outputs[0]

    def __call__(self, images, target_label=None):
        self.model.zero_grad(set_to_none=True)
        logits, _ = self.model(images)
        if target_label is None:
            target_label = logits.argmax(dim=1)
        elif not torch.is_tensor(target_label):
            target_label = torch.full(
                (images.shape[0],), int(target_label), device=logits.device, dtype=torch.long
            )
        score = logits.gather(1, target_label.reshape(-1, 1)).sum()
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)
        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        return (cam - cam_min) / (cam_max - cam_min).clamp_min(1e-8)

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


# Public name used by the design specification; the exact implementation is above.
CrossAttentionFusion = ExactCrossAttentionFusion
