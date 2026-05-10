import argparse
import glob
import os
import sys
import time
import warnings
from typing import List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
from loguru import logger
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from df.checkpoint import load_model as load_model_cp
from df.config import config
from df.df_utils import as_complex, as_real, download_file, get_cache_dir, get_norm_alpha
from df.io import load_audio, resample, save_audio
from df.logger import init_logger
from df.model import ModelParams
from df.modules import get_device
from df.version import version
from libdf import DF, erb, erb_norm, unit_norm

PRETRAINED_MODELS = ("DeepFilterNet", "DeepFilterNet2", "DeepFilterNet3")
DEFAULT_MODEL = "DeepFilterNet3"

audio_ml_home = os.getenv("audio_ml_home")
audio_ml = os.path.join(audio_ml_home, "audio_ml")
sys.path.append(audio_ml)

from library.utilities.environment_management import get_model_dir


class AudioDataset(Dataset):
    def __init__(self, files: List[str], sr: int) -> None:
        super().__init__()
        self.files = []
        for file in files:
            if not os.path.isfile(file):
                logger.warning(f"File not found: {file}. Skipping...")
            self.files.append(file)
        self.sr = sr

    def __getitem__(self, index) -> Tuple[str, Tensor, int]:
        fn = self.files[index]
        audio, meta = load_audio(fn, self.sr, "cpu")
        return fn, audio, meta.sample_rate

    def __len__(self):
        return len(self.files)


def auralize_dual_stage_on_folder(
    input_dir,
    output_dir,
    model_name,
    compensate_delay=True,
    atten_lim_db=None,
    epoch="best",
    log_level="INFO",
    mask_only=False,
):
    """Function for auralizing all wav files in a folder using the dual stage model.
    This function finds all wav files in the given input directory and calls
    auralize_dual_stage_on_files.

    Args:
        input_dir (str/Path): Directory containing wav files to be auralized.
        output_dir (str/Path): Directory where auralized files should be stored.
        model_name (str): Name of the Gen2.1 model to be auralized.  Must be located in the
            get_model_dir directory.
        compensate_delay (bool): If the audio should be padded to compensate for delay due to
            STFT/ISTFT.
        atten_lim_db (float/None): An optional noise attenuation limit in dB. E.g. an attenuation
            limit of 12 dB only suppresses 12 dB and keeps the remaining noise in the resulting
            audio.
        epoch (str): Checkpoint epoch to load. Options are `best`, `latest`, `<int>`, and `none`.
            `none` disables checkpoint loading. Defaults to `best`.
        log_level (str): Control amount of logging. Defaults to `INFO`.
        mask_only (bool): If only the ERB masking bands are applied.

    """
    # get all wav files in the input folder (as full paths)
    input_files = glob.glob(os.path.join(input_dir, "*.wav"))

    # run inference on all these files
    auralize_dual_stage_on_files(
        input_files=input_files,
        output_dir=output_dir,
        model_name=model_name,
        compensate_delay=compensate_delay,
        atten_lim_db=atten_lim_db,
        epoch=epoch,
        log_level=log_level,
        mask_only=mask_only,
    )


def auralize_dual_stage_on_files(
    input_files,
    output_dir,
    model_name,
    compensate_delay=True,
    atten_lim_db=None,
    epoch="best",
    log_level="INFO",
    mask_only=False,
):
    """Function for auralizing a given list of auduo files with a dual stage model.
    To run on a folder of files, call the auralize_dual_stage_on_folder function.

    Args:
        input_files (list): List of wav files to be auralized with the dual stage model.
        output_dir (str/Path): Directory where auralized files should be stored.
        model_name (str): Name of the Gen2.1 model to be auralized.  Must be located in the
            get_model_dir directory.
        compensate_delay (bool): If the audio should be padded to compensate for delay due to
            STFT/ISTFT.
        atten_lim_db (float/None): An optional noise attenuation limit in dB. E.g. an attenuation
            limit of 12 dB only suppresses 12 dB and keeps the remaining noise in the resulting
            audio.
        epoch (str): Checkpoint epoch to load. Options are `best`, `latest`, `<int>`, and `none`.
            `none` disables checkpoint loading. Defaults to `best`.
        log_level (str): Control amount of logging. Defaults to `INFO`.
        mask_only (bool): If only the ERB masking bands are applied.

    """
    # Make output directory
    os.makedirs(output_dir, exist_ok=True)

    # get the directory of the current model
    model_base_dir = os.path.join(get_model_dir(), model_name)
    # check model exists
    if not os.path.exists(model_base_dir):
        raise FileNotFoundError(f"Model {model_name} does not exist in {get_model_dir()}")

    # initialize model states
    initialized_model_parameters = init_df(
        model_base_dir,
        log_level=log_level,
        config_allow_defaults=True,
        epoch=epoch,
        mask_only=mask_only,
    )
    n_samples = len(input_files)

    # iterate through dataloader, auralizing files
    for file_counter, input_file in enumerate(input_files):
        progress = (file_counter + 1) / n_samples * 100

        auralize_dual_stage_on_file(
            input_filepath=input_file,
            output_filepath=os.path.join(output_dir, os.path.basename(input_file)),
            initialized_model_parameters=initialized_model_parameters,
            compensate_delay=compensate_delay,
            atten_lim_db=atten_lim_db,
            log_level=log_level,
        )

        progress_string = f"{progress:2.0f}% | " if n_samples > 1 else ""
        logger.info(f"{progress_string}")


def auralize_dual_stage_on_file(
    input_filepath,
    output_filepath,
    initialized_model_parameters=None,
    model_name=None,
    compensate_delay=True,
    atten_lim_db=None,
    epoch="best",
    log_level="INFO",
    mask_only=False,
    apply_suffix=True,
):
    """Function for auralizing a given audio file with a dual stage model.
    To run on a list of files, call the auralize_dual_stage_on_files function.
    To run on a folder of files, call the auralize_dual_stage_on_folder function.

    Args:
        input_filepath (str/Path): Full filepath to wav file to be auralized with the dual stage
            model.
        output_filepath (str/Path): Full filepath to the file to store the denoised file,
            including filename and extension.
        initialized_model_parameters (tuple): Tuple containing the pre-initialized model, as
            obtained with initialized_model_parameters = init_df(kwargs**).
            If not provided, the model_name, log_level, epoch, and mask_only input parameters will
            be used to initialize a new instance of the dual_stage model.
            For running this function in a loop, it is recommended to use the
            initialized_model_parameters outside of the loop and pass this in each iteration.
            See auralize_dual)stage_on_files as an example usage of this.
        model_name (str): Name of the Gen2.1 model to be auralized.  Must be located in the
            get_model_dir directory.
            NOTE: this is only used if the initialized_model_parameters is None.
        compensate_delay (bool): If the audio should be padded to compensate for delay due to
            STFT/ISTFT.
        atten_lim_db (float/None): An optional noise attenuation limit in dB. E.g. an attenuation
            limit of 12 dB only suppresses 12 dB and keeps the remaining noise in the resulting
            audio.
        epoch (str): Checkpoint epoch to load. Options are `best`, `latest`, `<int>`, and `none`.
            `none` disables checkpoint loading. Defaults to `best`.
            NOTE: this is only used if the initialized_model_parameters is None.
        log_level (str): Control amount of logging. Defaults to `INFO`.
            NOTE: this is only used if the initialized_model_parameters is None.
        mask_only (bool): If only the ERB masking bands are applied.

    """
    ################
    # Initialize the model if required
    ################
    if initialized_model_parameters is None:
        if model_name is None:
            raise ValueError(
                "Model is not pre-initialized (initialized_model_parameters), and model_name is "
                "None.  Please provide one."
            )
        # get the directory of the current model
        model_base_dir = os.path.join(get_model_dir(), model_name)
        # check model exists
        if not os.path.exists(model_base_dir):
            raise FileNotFoundError(f"Model {model_name} does not exist in {get_model_dir()}")
        # Model is not loaded externally to this function, initialize it internally
        model, df_state, suffix, _ = init_df(
            model_base_dir,
            log_level=log_level,
            config_allow_defaults=True,
            epoch=epoch,
            mask_only=mask_only,
        )
    elif isinstance(initialized_model_parameters, tuple):
        if len(initialized_model_parameters) != 4:
            raise ValueError(f"initialized_model_parameters does not contain 4 parameters.")
        model, df_state, suffix, epoch = initialized_model_parameters
    else:
        raise ValueError("Unknown format of initialized_model_parameters")

    ################
    # Load audio data from file, sample rate convert if required
    ################
    # get the sample rate of the current model
    model_sample_rate = ModelParams().sr
    # Loading with soundfile as torchaudio hard clips at 0dBFS
    audio_data, original_sampling_rate = sf.read(input_filepath, dtype=np.float32, always_2d=True)
    audio_data = torch.FloatTensor(audio_data.T)
    audio_data = resample(audio_data, original_sampling_rate, model_sample_rate)

    ################
    # Perform inference
    ################
    # start time logging
    processing_start_time_s = time.time()  # time how long processing takes

    enhanced_audio = enhance(
        model=model,
        df_state=df_state,
        audio=audio_data,
        pad=compensate_delay,
        atten_lim_db=atten_lim_db,
    )

    # logging processing info
    processing_end_time_s = time.time()
    audio_duration_s = audio_data.shape[-1] / model_sample_rate
    processing_time_s = processing_end_time_s - processing_start_time_s
    real_time_factor = processing_time_s / audio_duration_s
    logger.info(
        f"Enhanced noisy audio file '{os.path.basename(input_filepath)}' in {processing_time_s:.2f}s (RT factor: {real_time_factor:.3f})"
    )

    ################
    # Save file
    ################
    # Make output directory (if required)
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)

    # overwrite suffix if it's not requested
    if not apply_suffix:
        suffix = None

    # save audio, uses soundfile on the backend
    save_audio(
        output_filepath,
        enhanced_audio.to("cpu"),
        sr=model_sample_rate,
        suffix=suffix,
        log=False,
        dtype=torch.float32,
    )


def get_model_basedir(m: Optional[str]) -> str:
    if m is None:
        m = DEFAULT_MODEL
    is_default_model = m in PRETRAINED_MODELS
    if is_default_model:
        return maybe_download_model(m)
    return m


def init_df(
    model_base_dir: Optional[str] = None,
    log_level: str = "INFO",
    log_file: Optional[str] = "enhance.log",
    config_allow_defaults: bool = True,
    epoch: Union[str, int, None] = "best",
    default_model: str = DEFAULT_MODEL,
    mask_only: bool = False,
    streaming_processing: bool = False,
) -> Tuple[nn.Module, DF, str, int]:
    """Initializes and loads config, model and deep filtering state.

    Args:
        model_base_dir (str): Path to the model directory containing checkpoint and config. If None,
            load the pretrained DeepFilterNet2 model.
        log_level (str): Control amount of logging. Defaults to `INFO`.
        log_file (str): Optional log file name. None disables it. Defaults to `enhance.log`.
        config_allow_defaults (bool): Whether to allow initializing new config values with defaults.
        epoch (str): Checkpoint epoch to load. Options are `best`, `latest`, `<int>`, and `none`.
            `none` disables checkpoint loading. Defaults to `best`.
        mask_only (bool): If only the ERB masking bands are applied.

    Returns:
        model (nn.Modules): Intialized model, moved to GPU if available.
        df_state (DF): Deep filtering state for stft/istft/erb
        suffix (str): Suffix based on the model name. This can be used for saving the enhanced
            audio.
        epoch (int): Epoch number of the loaded checkpoint.
    """
    try:
        from icecream import ic, install

        ic.configureOutput(includeContext=True)
        install()
    except ImportError:
        pass
    use_default_model = model_base_dir is None or model_base_dir in PRETRAINED_MODELS
    model_base_dir = get_model_basedir(model_base_dir or default_model)

    if not os.path.isdir(model_base_dir):
        raise NotADirectoryError("Base directory not found at {}".format(model_base_dir))
    log_file = os.path.join(model_base_dir, log_file) if log_file is not None else None
    init_logger(file=log_file, level=log_level, model=model_base_dir)
    if use_default_model:
        logger.info(f"Using {default_model} model at {model_base_dir}")
    config.load(
        os.path.join(model_base_dir, "config.ini"),
        config_must_exist=True,
        allow_defaults=config_allow_defaults,
        allow_reload=True,
    )
    config.set("STREAMING_PROCESSING", streaming_processing, bool, "DF")
    # check if use of postfilter is set in config file
    postfilter = config.get("mask_pf", bool, ModelParams().section)
    if postfilter:
        try:
            beta = config.get("pf_beta", float, ModelParams().section)
            beta = f"(beta: {beta})"
        except KeyError:
            beta = ""
        logger.info(f"Running with post-filter {beta}")

    model_parameters = ModelParams()
    df_state = DF(
        sr=model_parameters.sr,
        fft_size=model_parameters.fft_size,
        hop_size=model_parameters.hop_size,
        nb_bands=model_parameters.nb_erb,
        min_nb_erb_freqs=model_parameters.min_nb_freqs,
    )
    checkpoint_dir = os.path.join(model_base_dir, "checkpoints")
    load_cp = epoch is not None and not (isinstance(epoch, str) and epoch.lower() == "none")
    if not load_cp:
        checkpoint_dir = None
    mask_only = mask_only or config(
        "mask_only", cast=bool, section="train", default=False, save=False
    )
    model, epoch = load_model_cp(checkpoint_dir, df_state, epoch=epoch, mask_only=mask_only)
    if (epoch is None or epoch == 0) and load_cp:
        logger.error("Could not find a checkpoint")
        exit(1)
    logger.debug(f"Loaded checkpoint from epoch {epoch}")
    model = model.to(get_device())
    # Set suffix to model name
    suffix = os.path.basename(os.path.abspath(model_base_dir))
    if postfilter:
        suffix += "_pf"
    if mask_only:
        suffix += "_mask_only"
    logger.info("Running on device {}".format(get_device()))
    logger.info("Model loaded")
    return model, df_state, suffix, epoch


def df_features(audio: Tensor, df: DF, nb_df: int, device=None) -> Tuple[Tensor, Tensor, Tensor]:
    spec = df.analysis(audio.numpy())  # [C, Tf] -> [C, Tf, F]
    a = get_norm_alpha(False)
    erb_fb = df.erb_widths()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        erb_feat = torch.as_tensor(erb_norm(erb(spec, erb_fb), a)).unsqueeze(1)
    spec_feat = as_real(torch.as_tensor(unit_norm(spec[..., :nb_df], a)).unsqueeze(1))
    spec = as_real(torch.as_tensor(spec).unsqueeze(1))
    if device is not None:
        spec = spec.to(device)
        erb_feat = erb_feat.to(device)
        spec_feat = spec_feat.to(device)
    return spec, erb_feat, spec_feat


def df_features_from_spectrogram(
    spec: Tensor,
    df: DF,
    nb_df: int,
    device=None,
) -> Tuple[Tensor, Tensor]:
    """Get df-spectrogram features (ERB and normalized spectrogram features) from the input spectrogram.
    We use the same namings as deepfilternet variable namings inside dual_stage to not confuse the vars.

    Args:
        spec (nd.array): spectrogram input
        df (DF): DF state for STFT/ISTFT and feature calculation.
        nb_df: Number of frequencies to run deepfiltering

    Returns:
        spec (Tensor): spectrogram in Tensor format
        erb_feat (Tensor): ERB features extracted by DF
        spec_feat (Tensor): Spectrogram features extracted by DF
    """
    a = get_norm_alpha(False)
    erb_fb = df.erb_widths()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        erb_feat = torch.as_tensor(erb_norm(erb(spec, erb_fb), a)).unsqueeze(1)
    spec_feat = as_real(torch.as_tensor(unit_norm(spec[..., :nb_df], a)).unsqueeze(1))
    spec = as_real(torch.as_tensor(spec).unsqueeze(1))
    if device is not None:
        spec = spec.to(device)
        erb_feat = erb_feat.to(device)
        spec_feat = spec_feat.to(device)
    return spec, erb_feat, spec_feat


@torch.no_grad()
def enhance(
    model: nn.Module, df_state: DF, audio: Tensor, pad=True, atten_lim_db: Optional[float] = None
):
    """Enhance a single audio given a preloaded model and DF state.

    Args:
        model (nn.Module): A DeepFilterNet model.
        df_state (DF): DF state for STFT/ISTFT and feature calculation.
        audio (Tensor): Time domain audio of shape [C, T]. Sampling rate needs to match to `model`
            and `df_state`.
        pad (bool): Pad the audio to compensate for delay due to STFT/ISTFT.
        atten_lim_db (float): An optional noise attenuation limit in dB. E.g. an attenuation limit
            of 12 dB only suppresses 12 dB and keeps the remaining noise in the resulting audio.

    Returns:
        enhanced audio (Tensor): If `pad` was `False` of shape [C, T'] where T'<T slightly delayed
            due to STFT. If `pad` was `True` it has the same shape as the input.
    """
    model.eval()
    bs = audio.shape[0]
    if hasattr(model, "reset_h0"):
        model.reset_h0(batch_size=bs, device=get_device())
    orig_len = audio.shape[-1]
    n_fft, hop = 0, 0
    if pad:
        n_fft, hop = df_state.fft_size(), df_state.hop_size()
        # Pad audio to compensate for the delay due to the real-time STFT implementation
        audio = F.pad(audio, (0, n_fft))
    nb_df = getattr(model, "nb_df", getattr(model, "df_bins", ModelParams().nb_df))
    spec, erb_feat, spec_feat = df_features(audio, df_state, nb_df, device=get_device())
    enhanced = model(spec.clone(), erb_feat, spec_feat)[0].cpu()
    enhanced = as_complex(enhanced.squeeze(1))
    if atten_lim_db is not None and abs(atten_lim_db) > 0:
        lim = 10 ** (-abs(atten_lim_db) / 20)
        enhanced = as_complex(spec.squeeze(1).cpu()) * lim + enhanced * (1 - lim)
    audio = torch.as_tensor(df_state.synthesis(enhanced.numpy()))
    if pad:
        # The frame size is equal to p.hop_size. Given a new frame, the STFT loop requires e.g.
        # ceil((n_fft-hop)/hop). I.e. for 50% overlap, then hop=n_fft//2
        # requires 1 additional frame lookahead; 75% requires 3 additional frames lookahead.
        # Thus, the STFT/ISTFT loop introduces an algorithmic delay of n_fft - hop.
        assert n_fft % hop == 0  # This is only tested for 50% and 75% overlap
        d = n_fft - hop
        audio = audio[:, d : orig_len + d]
    return audio


def maybe_download_model(name: str = DEFAULT_MODEL) -> str:
    """Download a DeepFilterNet model.

    Args:
        - name (str): Model name. Currently needs to one of `[DeepFilterNet, DeepFilterNet2]`.

    Returns:
        - base_dir: Return the model base directory as string.
    """
    cache_dir = get_cache_dir()
    if name.endswith(".zip"):
        name = name.removesuffix(".zip")
    model_dir = os.path.join(cache_dir, name)
    if os.path.isfile(os.path.join(model_dir, "config.ini")) or os.path.isdir(
        os.path.join(model_dir, "checkpoints")
    ):
        return model_dir
    os.makedirs(cache_dir, exist_ok=True)
    url = f"https://github.com/Rikorose/DeepFilterNet/raw/main/models/{name}"
    download_file(url + ".zip", cache_dir, extract=True)
    return model_dir


def parse_epoch_type(value: str) -> Union[int, str]:
    try:
        return int(value)
    except ValueError:
        assert value in ("best", "latest")
        return value


class PrintVersion(argparse.Action):
    def __init__(self, option_strings, dest):
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            nargs=0,
            required=False,
            help="Print DeepFilterNet version information",
        )

    def __call__(self, *args):
        print("DeepFilterNet", version)
        exit(0)


def setup_df_argument_parser(
    default_log_level: str = "INFO", parser=None
) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-base-dir",
        "-m",
        type=str,
        default=None,
        help="Model directory containing checkpoints and config. "
        "To load a pretrained model, you may just provide the model name, e.g. `DeepFilterNet`. "
        "By default, the pretrained DeepFilterNet2 model is loaded.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=None,
        help="Directory in which the enhanced audio files will be stored.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=default_log_level,
        help="Logger verbosity. Can be one of (debug, info, error, none)",
    )
    parser.add_argument("--debug", "-d", action="store_const", const="DEBUG", dest="log_level")
    parser.add_argument(
        "--epoch",
        "-e",
        default="best",
        type=parse_epoch_type,
        help="Epoch for checkpoint loading. Can be one of ['best', 'latest', <int>].",
    )
    parser.add_argument("-v", "--version", action=PrintVersion)
    return parser


def parse_args():
    """helper function to parse arguments into main"""
    # create the default Dual Stage argument parser
    parser = setup_df_argument_parser()
    parser.add_argument(
        "--no-delay-compensation",
        dest="compensate_delay",
        action="store_false",
        help="Dont't add some paddig to compensate the delay introduced by the real-time "
        "STFT/ISTFT implementation.",
    )
    parser.add_argument(
        "--atten-lim",
        "-a",
        type=int,
        default=None,
        help="Attenuation limit in dB by mixing the enhanced signal with the noisy signal.",
    )
    parser.add_argument(
        "noisy_audio_files",
        type=str,
        nargs="*",
        help="List of noisey audio files to be enhanced.",
    )
    parser.add_argument(
        "--noisy-dir",
        "-i",
        type=str,
        default=None,
        help="Input directory containing noisy audio files. Use instead of `noisy_audio_files`.",
    )
    parser.add_argument(
        "--no-df-stage",
        action="store_true",
        help="If set, will only run the ERB masking section of the model.",
    )
    parser.add_argument(
        "--model-name",
        "-mn",  # -m taken by --model-base-dir
        type=str,
        default=None,
        help="Name of the model to be used for auralization. Should be located in get_model_dir()",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # unpack arguments
    input_dir = args.noisy_dir
    noisy_audio_files = args.noisy_audio_files
    output_dir = args.output_dir
    model_name = args.model_name
    compensate_delay = args.compensate_delay
    atten_lim_db = args.atten_lim
    epoch = args.epoch
    log_level = args.log_level
    mask_only = args.no_df_stage

    if input_dir is not None:
        if len(noisy_audio_files) > 0:
            raise ValueError(
                "Only one of `noisy_audio_files` or `noisy_dir` arguments are supported."
            )
        # run the inference on folder of files
        auralize_dual_stage_on_folder(
            input_dir=input_dir,
            output_dir=output_dir,
            model_name=model_name,
            compensate_delay=True,
            atten_lim_db=None,
            epoch=epoch,
            log_level=log_level,
            mask_only=mask_only,
        )
    else:
        assert len(noisy_audio_files) > 0, "No audio files provided"
        input_files = noisy_audio_files
        if isinstance(input_files, str):
            input_files = [input_files]

        auralize_dual_stage_on_files(
            input_files=input_files,
            output_dir=output_dir,
            model_name=model_name,
            compensate_delay=True,
            atten_lim_db=None,
            epoch=epoch,
            log_level=log_level,
            mask_only=mask_only,
        )
