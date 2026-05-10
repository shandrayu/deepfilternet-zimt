import argparse
from typing import Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from df.config import config
from df.model import ModelParams
from df.modules import get_device
from libdf import DF


class FeatureExtractor(nn.Module):
    def __init__(
        self,
        erb_widths,
        sr=32000,
        fft_size=640,
        hop_size=320,
        nb_bands=32,
        min_nb_freqs=2,
        nb_df=96,
        alpha=0.99,
        device="cpu",
    ):
        """
        This feature extractor helps to extract the input features which are
        fed into the DeepFilterNet models. Originally, this extraction process
        is fully written in Rust. However, since this is used primarily during
        training with model-as-loss, they have to be re-written in PyTorch to
        make a single functional graph for backpropagation.

        This is adopted from the Streaming features extraction written here:
        audio_ml/audio_ml/experimental/dual_stage/torchDF/torch_df_offline.py

        The original version is suitable for a single sample processing, and
        this code is modified to work for a batch of samples, effectively
        achieving 50x faster training speed.

        Torch Only Version, Can't be exported to ORT:
        - Complex type
        - rfft
        - fors
        """
        super().__init__()
        self.device = torch.device(device)

        assert hop_size * 2 == fft_size

        # To avoid confusions, kept variable names as the original code:
        # dual_stage/torchDF/torch_df_offline.py
        self.fft_size = fft_size
        self.frame_size = hop_size
        self.window_size = fft_size
        self.window_size_h = fft_size // 2
        self.freq_size = fft_size // 2 + 1  # F
        self.wnorm = 1.0 / (self.window_size**2 / (2 * self.frame_size))

        # Initialize the vorbis window: sin(pi/2*sin^2(pi*n/N))
        self.register_buffer("window", torch.zeros(self.fft_size))
        window_function = torch.sin(
            0.5 * torch.pi * (torch.arange(self.fft_size) + 0.5) / self.window_size_h
        )
        self.window = torch.sin(0.5 * torch.pi * window_function**2)

        self.sr = sr
        self.min_nb_freqs = min_nb_freqs
        self.nb_df = nb_df

        # Initializing erb features
        self.erb_ind = torch.from_numpy(np.array(erb_widths, dtype=int))
        self.n_erb_features = nb_bands

        self.erb_conv = nn.Conv1d(
            self.freq_size, self.n_erb_features, 1, bias=False, device=self.device
        ).requires_grad_(False)
        out_weight = torch.zeros(self.n_erb_features, self.freq_size, 1, device=self.device)

        ind_start = 0
        for ind_erb, erb_band_size in enumerate(self.erb_ind):
            out_weight[ind_erb, ind_start : ind_start + erb_band_size, 0] = 1 / erb_band_size
            ind_start += erb_band_size

        self.erb_conv.weight.copy_(out_weight)

        # Normalization
        self.mean_norm_init = [-60.0, -90.0]
        self.unit_norm_init = [0.001, 0.0001]

        # Alpha
        self.alpha = alpha

        # Init Buffers
        self.register_buffer(
            "band_unit_norm_state",
            torch.linspace(
                self.unit_norm_init[0],
                self.unit_norm_init[1],
                self.nb_df,
            ),
        )
        self.register_buffer(
            "erb_norm_state",
            torch.linspace(
                self.mean_norm_init[0],
                self.mean_norm_init[1],
                self.n_erb_features,
            ),
        )

        self.window = self.window.to(self.device)
        self.erb_ind = self.erb_ind.to(self.device)
        self.band_unit_norm_state = self.band_unit_norm_state.to(self.device)
        self.band_unit_norm_state = self.band_unit_norm_state[None, :]
        self.erb_norm_state = self.erb_norm_state.to(self.device)
        self.erb_norm_state = self.erb_norm_state[None, :]

    def erb(
        self,
        input_data: Tensor,
        db=True,
    ) -> Tensor:
        """
        Original code - pyDF/src/lib.rs - erb()
        Calculating ERB features for each frame in a single batch.

        Parameters:
            input_data:     Float[B, T, F] - audio spectrogram
            db:             Boolean to convert to dB scale or not.

        Returns:
            erb_features:   Float[B, T, ERB] - erb features for given spectrogram
        """

        input_specs_squared = input_data.real**2 + input_data.imag**2
        input_specs_squared = torch.transpose(input_specs_squared, 1, 2)
        erb_features = self.erb_conv(input_specs_squared)
        erb_features = torch.transpose(erb_features, 1, 2)

        # Convergins given features into DB scale
        if db:
            erb_features = 10.0 * torch.log10(erb_features + 1e-10)

        return erb_features

    def erb_norm_time(
        self,
        input_data: Tensor,
        alpha: float = 0.9,
    ) -> Tensor:
        """
        Original code - libDF/src/transforms.rs - erb_norm()
        Normalizing ERB features. And updates the normalization state on every step.
        Adapted to run as a batch of samples for training.

        Parameters:
            input_data:     Float[B, T, ERB] - erb features
            alpha:          float - alpha value

        Returns:
            output:         Float[B, T, ERB] - normalized erb features
        """

        output = []

        for in_step in range(input_data.shape[1]):
            output.append(self.band_mean_norm_erb(input_data[:, in_step, :], alpha))

        return torch.stack(output, dim=1)

    def band_mean_norm_erb(
        self,
        xs: Tensor,
        alpha: float,
        denominator: float = 40.0,
    ):
        """
        Original code - libDF/src/lib.rs - band_mean_norm()
        Normalizing ERB features. And updates the normalization state.

        Parameters:
            xs:             Float[ERB] - erb features
            alpha:          float - alpha value which is needed for adaptation of the normalization state for given scale.
            denominator:    float - denominator for normalization

        Returns:
            output:         Float[ERB] - normalized erb features
        """
        # # THIS IS THE CORRECT VERSION -- UNTESTED
        # self.erb_norm_state_new = torch.lerp(xs, self.erb_norm_state, alpha)
        # output = (xs - self.erb_norm_state_new) / denominator

        # This version is used for all the model_as_loss models as of now,
        # and it has an error that the erb_norm_state variable is carried
        # forward for subsequent samples in every iteration, when they should
        # be completely independent. We do not know if this adds to the
        # performance by providing some regularisation or if the performance
        # could be further improved by correcting this in the aforementioned
        # commented code.
        self.erb_norm_state = torch.lerp(
            xs,
            self.erb_norm_state,
            alpha,
        )
        output = (xs - self.erb_norm_state) / denominator

        return output

    def unit_norm_time(
        self,
        input_data: Tensor,
        alpha: float = 0.9,
    ) -> Tensor:
        """
        Original code - libDF/src/transforms.rs - unit_norm()
        Normalizing Deep Filtering features. And updates the normalization state for every step.
        Adapted to run as a batch of samples for training.

        Parameters:
            input_data:     Complex[B, T, DF] - deep filtering features
            alpha:          float - alpha value

        Returns:
            output:         Complex[B, T, DF] - normalized deep filtering features
        """

        output = []

        for in_step in range(input_data.shape[1]):
            output.append(self.band_unit_norm(input_data[:, in_step, :], alpha))

        output = torch.stack(output, dim=1)

        return output

    def band_unit_norm(
        self,
        xs: Tensor,
        alpha: float,
    ) -> Tensor:
        """
        Original code - libDF/src/lib.rs - band_unit_norm()
        Normalizing Deep Filtering features. And updates the normalization state.

        Parameters:
            xs:             Complex[DF] - deep filtering features
            alpha:          float - alpha value which is needed for adaptation of the normalization state for given scale.

        Returns:
            output:         Complex[DF] - normalized deep filtering features
        """
        # # THIS IS THE CORRECT VERSION - UNTESTED
        # self.band_unit_norm_state_new = torch.lerp(xs.abs(), self.band_unit_norm_state, alpha)
        # output = xs / self.band_unit_norm_state_new.sqrt()

        # This version is used for all the model_as_loss models as of now,
        # and it has an error that the erb_norm_state variable is carried
        # forward for subsequent samples in every iteration, when they should
        # be completely independent. We do not know if this adds to the
        # performance by providing some regularisation or if the performance
        # could be further improved by correcting this in the aforementioned
        # commented code.
        self.band_unit_norm_state = torch.lerp(
            xs.abs(),
            self.band_unit_norm_state,
            alpha,
        )
        output = xs / self.band_unit_norm_state.sqrt()

        return output

    def df_features(
        self,
        input_specs: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Original code - DeepFilterNet/df/enhance - df_features()
        Generating the features for audio.
        CH = 1 implementation only.

        Parameters:
            input_specs:      Float[B, CH, T, F, 2] - Audio spectrogram for each frame, concated with previous frame. Complex as real.

        Returns:
            erb_feat:   Float[B, CH, T, ERB] - Normalized ERB features.
            spec_feat:  Float[B, CH, T, DF, 2] - Normalized deep filtering features. Complex as real.
        """

        erb_feats = self.erb_norm_time(
            self.erb(input_specs),
            alpha=self.alpha,
        ).unsqueeze(1)
        spec_feats = torch.view_as_real(
            self.unit_norm_time(
                input_specs[..., : self.nb_df],
                alpha=self.alpha,
            )
        ).unsqueeze(1)
        input_specs = torch.view_as_real(input_specs).unsqueeze(1)

        return input_specs, erb_feats, spec_feats
