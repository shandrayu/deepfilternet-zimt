"""MetricGAN+ discriminators for DeepFilterNet integration.

Implements the baseline D0 (Conv2d + FC) and D4 (CKAN2d + KAN) discriminator
architectures from the MetricGAN+KAN paper (Mai et al., ICASSP 2025).

The discriminator learns to predict PESQ scores from paired spectrograms
(enhanced + reference). During generator training, the frozen discriminator
provides a differentiable PESQ proxy loss.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from pesq import pesq
from torch import Tensor
from torch.nn.utils import spectral_norm
from typing import Optional

try:
    from efficient_kan import KANLinear  # from MetricGAN-KAN repo (add to PYTHONPATH)
except ImportError:
    KANLinear = None  # optional; only needed when metricgan.discriminator_type uses KAN


# ---------------------------------------------------------------------------
# PESQ batch computation
# ---------------------------------------------------------------------------

def pesq_score_single(clean: np.ndarray, enhanced: np.ndarray, sr: int = 16000) -> float:
    """Compute PESQ for a single utterance pair."""
    try:
        return pesq(sr, clean, enhanced, "wb")
    except Exception:
        return -1.0


def batch_pesq(
    clean_td: Tensor,
    enhanced_td: Tensor,
    source_sr: int = 48000,
    n_jobs: int = -1,
) -> Optional[Tensor]:
    """Compute normalized PESQ scores for a batch.

    Resamples from source_sr to 16kHz if needed (PESQ requires 16kHz).

    Args:
        clean_td: Clean waveforms [B, T] at source_sr.
        enhanced_td: Enhanced waveforms [B, T] at source_sr.
        source_sr: Input sample rate (default 48000 for DeepFilterNet).
        n_jobs: Number of parallel workers (-1 = all cores).

    Returns:
        Tensor of normalized PESQ scores [B] in [0, 1], or None if any
        utterance failed (e.g. silent segment).
    """
    from joblib import Parallel, delayed
    import torchaudio

    if source_sr != 16000:
        resampler = torchaudio.transforms.Resample(source_sr, 16000).to(clean_td.device)
        clean_td = resampler(clean_td)
        enhanced_td = resampler(enhanced_td)

    clean_np = clean_td.detach().cpu().numpy()
    enhanced_np = enhanced_td.detach().cpu().numpy()

    scores = Parallel(n_jobs=n_jobs)(
        delayed(pesq_score_single)(c, e, 16000)
        for c, e in zip(clean_np, enhanced_np)
    )
    scores = np.array(scores)

    if -1.0 in scores:
        return None

    # Normalize to [0, 1]: PESQ range is [-0.5, 4.5], so (pesq + 0.5) / 5
    normalized = (scores + 0.5) / 5.0
    return torch.FloatTensor(normalized)


# ---------------------------------------------------------------------------
# Spectrogram computation for discriminator input
# ---------------------------------------------------------------------------

def compute_disc_features(
    degraded_td: Tensor,
    reference_td: Tensor,
    source_sr: int = 48000,
    target_sr: int = 16000,
    n_fft: int = 512,
    hop_length: int = 256,
    win_length: int = 512,
) -> Tensor:
    """Compute 2-channel log-magnitude spectrogram input for discriminator.

    Resamples from source_sr to target_sr (16kHz, matching MetricGAN+ conventions)
    before computing spectrograms.

    Args:
        degraded_td: Degraded (enhanced or noisy) waveform [B, T] at source_sr.
        reference_td: Reference (clean) waveform [B, T] at source_sr.
        source_sr: Input sample rate (default 48000 for DeepFilterNet).
        target_sr: Target sample rate for discriminator (default 16000).
        n_fft: FFT size.
        hop_length: Hop size.
        win_length: Window length.

    Returns:
        Tensor of shape [B, 2, F, T'] where F = n_fft//2 + 1.
    """
    import torchaudio

    # Resample to 16kHz (MetricGAN+ convention, also required for PESQ)
    if source_sr != target_sr:
        resampler = torchaudio.transforms.Resample(source_sr, target_sr).to(degraded_td.device)
        degraded_td = resampler(degraded_td)
        reference_td = resampler(reference_td)

    window = torch.hann_window(win_length, device=degraded_td.device)

    def _mag(x: Tensor) -> Tensor:
        spec = torch.stft(x, n_fft, hop_length, win_length, window, return_complex=True)
        mag = spec.abs().clamp(min=1e-7).pow(0.5)  # power=0.5 compression
        return torch.log1p(mag)

    deg_spec = _mag(degraded_td)   # [B, F, T']
    ref_spec = _mag(reference_td)  # [B, F, T']

    # Truncate to same time length
    t = min(deg_spec.shape[-1], ref_spec.shape[-1])
    return torch.cat(
        [deg_spec[..., :t].unsqueeze(1), ref_spec[..., :t].unsqueeze(1)],
        dim=1,
    )  # [B, 2, F, T']


# ---------------------------------------------------------------------------
# D0: MetricGAN+ baseline discriminator (Conv2d + FC)
# ---------------------------------------------------------------------------

class MetricDiscriminatorD0(nn.Module):
    """Baseline MetricGAN+ discriminator from Fu et al. (2021).

    Architecture: BN -> 4x Conv2d(5x5, spectral norm) -> GAP -> 3x FC.
    """

    def __init__(self, kernel_size=(5, 5), base_channels=15):
        super().__init__()
        self.BN = nn.BatchNorm2d(num_features=2, momentum=0.01)

        self.conv1 = self._conv_layer(2, base_channels, kernel_size)
        self.conv2 = self._conv_layer(base_channels, base_channels, kernel_size)
        self.conv3 = self._conv_layer(base_channels, base_channels, kernel_size)
        self.conv4 = self._conv_layer(base_channels, base_channels, kernel_size)

        self.linear1 = self._fc_layer(base_channels, 50)
        self.linear2 = self._fc_layer(50, 10)
        self.linear3 = self._fc_layer(10, 1)

        self.activation = nn.LeakyReLU(negative_slope=0.3)

    @staticmethod
    def _conv_layer(in_ch, out_ch, kernel_size):
        layer = nn.Conv2d(in_ch, out_ch, kernel_size)
        nn.init.xavier_uniform_(layer.weight, gain=1.0)
        nn.init.zeros_(layer.bias)
        return spectral_norm(layer)

    @staticmethod
    def _fc_layer(in_size, out_size):
        layer = nn.Linear(in_size, out_size)
        nn.init.xavier_uniform_(layer.weight, gain=1.0)
        nn.init.zeros_(layer.bias)
        return spectral_norm(layer)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [B, 2, F, T] concatenated degraded + reference spectrograms.
        Returns:
            [B, 1] predicted metric score.
        """
        out = self.BN(x)

        out = self.activation(self.conv1(out))
        out = self.activation(self.conv2(out))
        out = self.activation(self.conv3(out))
        out = self.activation(self.conv4(out))

        out = torch.mean(out, (2, 3))  # Global average pooling

        out = self.activation(self.linear1(out))
        out = self.activation(self.linear2(out))
        out = self.linear3(out)

        return out


# ---------------------------------------------------------------------------
# D4: MetricGAN+KAN discriminator (CKAN2d + KAN)
# ---------------------------------------------------------------------------

class MetricDiscriminatorD4(nn.Module):
    """MetricGAN+KAN D4 discriminator from Mai et al. (ICASSP 2025).

    Architecture: BN -> 3x KANConv2DLayer(5x5) -> GAP -> KANLinear.
    Best performing discriminator in the paper (PESQ 3.30 vs 2.89 baseline).
    """

    def __init__(
        self,
        kernel_size=(5, 5),
        base_channels=15,
        num_conv_layers=3,
        grid_size=5,
        spline_order=3,
    ):
        super().__init__()
        from kan_convs import KANConv2DLayer  # from MetricGAN-KAN repo (add to PYTHONPATH)

        self.BN = nn.BatchNorm2d(num_features=2, momentum=0.01)

        conv_layers = [
            KANConv2DLayer(2, base_channels, kernel_size, base_activation=nn.SiLU,
                           spline_order=spline_order, grid_size=grid_size),
        ]
        for _ in range(num_conv_layers - 1):
            conv_layers.append(
                KANConv2DLayer(base_channels, base_channels, kernel_size,
                               base_activation=nn.SiLU,
                               spline_order=spline_order, grid_size=grid_size),
            )
        self.convs = nn.Sequential(*conv_layers)

        self.kan_linear = KANLinear(
            in_features=base_channels,
            out_features=1,
            grid_size=grid_size,
            spline_order=spline_order,
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [B, 2, F, T] concatenated degraded + reference spectrograms.
        Returns:
            [B, 1] predicted metric score.
        """
        out = self.BN(x)
        out = self.convs(out)
        out = torch.mean(out, (2, 3))  # Global average pooling
        out = self.kan_linear(out)
        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_metric_discriminator(config_fn) -> Optional[nn.Module]:
    """Create a metric discriminator from DeepFilterNet config.

    Args:
        config_fn: DeepFilterNet config accessor.

    Returns:
        Discriminator module, or None if factor <= 0.
    """
    factor = config_fn("factor", 0.0, float, section="metricgan")
    if factor <= 0:
        return None

    disc_type = config_fn("discriminator_type", "d0", str, section="metricgan")
    kernel_size = (5, 5)
    base_channels = config_fn("base_channels", 15, int, section="metricgan")

    if disc_type == "d0":
        disc = MetricDiscriminatorD0(
            kernel_size=kernel_size,
            base_channels=base_channels,
        )
    elif disc_type == "d4":
        grid_size = config_fn("kan_grid_size", 5, int, section="metricgan")
        spline_order = config_fn("kan_spline_order", 3, int, section="metricgan")
        num_conv_layers = config_fn("num_conv_layers", 3, int, section="metricgan")
        disc = MetricDiscriminatorD4(
            kernel_size=kernel_size,
            base_channels=base_channels,
            num_conv_layers=num_conv_layers,
            grid_size=grid_size,
            spline_order=spline_order,
        )
    else:
        raise ValueError(f"Unknown discriminator_type: {disc_type}. Use 'd0' or 'd4'.")

    param_count = sum(p.numel() for p in disc.parameters() if p.requires_grad)
    logger.info(f"MetricGAN discriminator ({disc_type}): {param_count:,} parameters")
    return disc
