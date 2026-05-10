"""NOMAD perceptual loss — DeepFilterNet integration.

NOMAD (Non-Matching Audio Distance) uses a frozen wav2vec-2.0 backbone to compute
L1 distances across 13 internal transformer layers as a perceptual loss signal.

This module provides get_nomad_loss_from_config for DeepFilterNet's config system.
Handles:
  - 48kHz → 16kHz resampling (NOMAD requires 16kHz input)
  - Tensor shape: ISTFT output is [B, 1, T]; LossNetLayers.forward() does squeeze(1) internally
  - Frozen backbone: NOMAD weights do not update; gradients flow through to enhanced audio only
"""

from typing import Optional

import torch
import torch.nn as nn
import torchaudio

try:
    from nomad_audio import Nomad  # requires: fairseq in venv + /code/nomad/src on PYTHONPATH
except ImportError:
    Nomad = None  # optional; only needed when nomadloss.factor > 0


class NomadLossWrapper(nn.Module):
    """Perceptual loss using NOMAD (wav2vec-2.0 L1 distances across 13 layers).

    Resamples audio from model_sr to 16000 Hz before passing to NOMAD.
    NOMAD backbone weights are frozen; only gradients w.r.t. the enhanced audio
    flow through (same pattern as a VGG perceptual loss).
    """

    def __init__(self, factor: float, model_sr: int, device: str):
        super().__init__()
        self.factor = factor
        self.target_sr = 16000

        # Initialise NOMAD — downloads wav2vec_small.pt (~366 MB) and
        # nomad_best_model.pt on first use (stored in ./pt-models/).
        _nomad = Nomad(device=device)

        # Register NOMAD's internal nn.Modules so they are part of this
        # module's parameter/buffer tree and move correctly with .to(device).
        self.lossnet_layers = _nomad.lossnet_layers
        self.nomad_loss_fn = _nomad.nomad_loss

        # Freeze the NOMAD backbone — use as a fixed perceptual feature extractor.
        for p in self.lossnet_layers.parameters():
            p.requires_grad_(False)

        # Resampler (nn.Module → moves with .to(device) automatically).
        self.resample = torchaudio.transforms.Resample(model_sr, self.target_sr)

    def forward(self, enhanced: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        """Compute NOMAD perceptual loss.

        Args:
            enhanced: Enhanced time-domain audio [B, 1, T] at model_sr.
            clean:    Clean reference audio     [B, 1, T] at model_sr.

        Returns:
            Scalar loss = factor * sum of L1 distances across 13 wav2vec layers.
        """
        B, C, T = enhanced.shape
        # Resample: [B, 1, T] → flatten → [B, T_16k] → restore channel dim
        enh_16k = self.resample(enhanced.view(B * C, T)).view(B, C, -1)
        cln_16k = self.resample(clean.view(B * C, T)).view(B, C, -1)

        # Extract layer-wise features ([B, 1, T] → squeeze(1) inside lossnet_layers)
        enh_embeddings = self.lossnet_layers(enh_16k)
        cln_embeddings = self.lossnet_layers(cln_16k)

        loss = self.nomad_loss_fn(cln_embeddings, enh_embeddings)
        return self.factor * loss


def get_nomad_loss_from_config(config_fn) -> Optional["NomadLossWrapper"]:
    """Create NomadLossWrapper from DeepFilterNet config file."""
    factor = config_fn("factor", 0.0, float, section="nomadloss")

    if factor <= 0:
        return None

    model_sr = config_fn("sr", 48000, int, section="df")
    device = config_fn("device", "cuda", str, section="nomadloss")

    return NomadLossWrapper(factor=factor, model_sr=model_sr, device=device)
