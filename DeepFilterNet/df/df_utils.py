import collections
import math
import os
import random
import re
import subprocess
from socket import gethostname
from typing import Any, Optional, Set, Tuple, Union

import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf
from torch import Tensor
from torch.autograd import Function
from torch.types import Number

from df.config import config
from df.model import ModelParams


def get_rank() -> int:
    return int(os.environ.get("RANK", 0))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def is_main_process() -> bool:
    return get_rank() == 0


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", 1)) > 1


def find_last_checkpoint(folder: str, find_only_best_model=False) -> str:
    """
    Finds the .ckpt file with the highest epoch number in the given folder.

    Args:
        folder (str): Path to the folder containing checkpoint files.
        best (bool): To look from .ckpt.best model only or not.

    Returns:
        str: The filename of the best checkpoint with the highest epoch, or an empty string if none found.
    """

    # last_epoch is the highest numbered epoch, and not the best model per se.
    # Highest numbered epoch with the ".best" suffix in the model name is the best model.
    last_epoch, last_checkpoint = -1, ""

    # this regex helps to match any file in the folder which follows
    # our model checkpoint format, for example, model_123.ckpt.best
    # or model_123.ckpt (".best" being optional), ignoring any other files
    pattern = re.compile(r"model_(\d+)\.ckpt(\.best)?$")
    if find_only_best_model:
        # if we want to find the highest "best" epoch, use this regex
        pattern = re.compile(r"model_(\d+)\.ckpt\.best$")

    for filename in os.listdir(folder):
        match = pattern.match(filename)
        if match:
            epoch = int(match.group(1))
            if epoch > last_epoch:
                last_epoch, last_checkpoint = epoch, filename

    return last_epoch, last_checkpoint


def load_dereverb_targets(dual_stage_config):
    """
    Loads dereverb targets from config defaults with mode-specific overrides.

    Args:
        dual_stage_config: dual_stage config object with loaded model configuration

    Returns:
        label_drr: The target Direct-to-reverberant ratio
        label_offset: The offset before decay (ms)
        label_rt60: An RT-60 label from 0.0 till 1.0, correlated to the reverberation time as used in DF augmentations.
    """
    dereverb_mode = dual_stage_config("mode", "normal", str, section="dereverb_settings")
    assert dereverb_mode == "aggressive" or dereverb_mode == "normal" or dereverb_mode == "off"

    try:
        label_drr = dual_stage_config("drr", 0.6, float, section="dereverb_targets")
        label_offset = dual_stage_config("offset", 0.5, float, section="dereverb_targets")
        label_rt60 = dual_stage_config("rt60", 5.0, float, section="dereverb_targets")
    except Exception as e:
        raise ValueError(f"Missing expected field in dereverb targets config: {e}")

    if dereverb_mode != "normal":
        audio_ml_home = os.getenv("audio_ml_home")
        audio_ml = os.path.join(audio_ml_home, "audio_ml")

        dereverb_targets_config_file = os.path.join(
            audio_ml,
            "experimental",
            "dual_stage",
            "config",
            "targets",
            dereverb_mode + ".yaml",
        )

        override_config = OmegaConf.load(dereverb_targets_config_file)

        if hasattr(override_config.labels, "drr"):
            label_drr = override_config.labels.drr
        if hasattr(override_config.labels, "offset"):
            label_offset = override_config.labels.offset
        if hasattr(override_config.labels, "rt60"):
            label_rt60 = override_config.labels.rt60

    return label_drr, label_offset, label_rt60


def get_device():
    s = config("DEVICE", default="", section="train")
    if s == "":
        if torch.cuda.is_available():
            DEVICE = torch.device(f"cuda:{get_local_rank()}")
        elif torch.backends.mps.is_available():
            DEVICE = torch.device("mps")
        else:
            DEVICE = torch.device("cpu")
    else:
        DEVICE = torch.device(s)
    return DEVICE


def as_complex(x: Tensor):
    if torch.is_complex(x):
        return x
    if x.shape[-1] != 2:
        raise ValueError(f"Last dimension need to be of length 2 (re + im), but got {x.shape}")
    if x.stride(-1) != 1:
        x = x.contiguous()
    return torch.view_as_complex(x)


def as_real(x: Tensor):
    if torch.is_complex(x):
        return torch.view_as_real(x)
    return x


class angle_re_im(Function):
    """Similar to torch.angle but robustify the gradient for zero magnitude."""

    @staticmethod
    def forward(ctx, re: Tensor, im: Tensor):
        ctx.save_for_backward(re, im)
        return torch.atan2(im, re)

    @staticmethod
    def backward(ctx, grad: Tensor) -> Tuple[Tensor, Tensor]:
        re, im = ctx.saved_tensors
        grad_inv = grad / (re.square() + im.square()).clamp_min_(1e-10)
        return -im * grad_inv, re * grad_inv


class angle(Function):
    """Similar to torch.angle but robustify the gradient for zero magnitude."""

    @staticmethod
    def forward(ctx, x: Tensor):
        ctx.save_for_backward(x)
        return torch.atan2(x.imag, x.real)

    @staticmethod
    def backward(ctx, grad: Tensor):
        (x,) = ctx.saved_tensors
        grad_inv = grad / (x.real.square() + x.imag.square()).clamp_min_(1e-10)
        return torch.view_as_complex(torch.stack((-x.imag * grad_inv, x.real * grad_inv), dim=-1))


def check_finite_module(obj, name="Module", _raise=True) -> Set[str]:
    out: Set[str] = set()
    if isinstance(obj, torch.nn.Module):
        for name, child in obj.named_children():
            out = out | check_finite_module(child, name)
        for name, param in obj.named_parameters():
            out = out | check_finite_module(param, name)
        for name, buf in obj.named_buffers():
            out = out | check_finite_module(buf, name)
    if _raise and len(out) > 0:
        raise ValueError(f"{name} not finite during checkpoint writing including: {out}")
    return out


def make_np(x: Union[Tensor, np.ndarray, Number]) -> np.ndarray:
    """Transforms Tensor to numpy.
    Args:
      x: An instance of torch tensor or caffe blob name

    Returns:
        numpy.array: Numpy array
    """
    if isinstance(x, np.ndarray):
        return x
    if np.isscalar(x):
        return np.array([x])
    if isinstance(x, Tensor):
        return x.detach().cpu().numpy()
    raise NotImplementedError(
        "Got {}, but numpy array, scalar, or torch tensor are expected.".format(type(x))
    )


def get_norm_alpha(log: bool = True) -> float:
    p = ModelParams()
    a_ = _calculate_norm_alpha(sr=p.sr, hop_size=p.hop_size, tau=p.norm_tau)
    precision = 3
    a = 1.0
    while a >= 1.0:
        a = round(a_, precision)
        precision += 1
    if log:
        logger.info(f"Running with normalization window alpha = '{a}'")
    return a


def _calculate_norm_alpha(sr: int, hop_size: int, tau: float):
    """Exponential decay factor alpha for a given tau (decay window size [s])."""
    dt = hop_size / sr
    return math.exp(-dt / tau)


def check_manual_seed(seed: Optional[int] = None):
    """If manual seed is not specified, choose a random one and communicate it to the user."""
    seed = seed or random.randint(1, 10000)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    return seed


def get_git_root():
    """Returns the top level git directory or None if not called within the git repository."""
    try:
        git_local_dir = os.path.dirname(os.path.abspath(__file__))
        args = ["git", "-C", git_local_dir, "rev-parse", "--show-toplevel"]
        return subprocess.check_output(args).strip().decode()
    except subprocess.CalledProcessError:
        return None


def get_commit_hash():
    """Returns the current git commit."""
    try:
        git_dir = get_git_root()
        if git_dir is None:
            return None
        args = ["git", "-C", git_dir, "rev-parse", "--short", "--verify", "HEAD"]
        return subprocess.check_output(args).strip().decode()
    except subprocess.CalledProcessError:
        # probably not in git repo
        return None


def get_host() -> str:
    return gethostname()


def get_branch_name():
    try:
        git_dir = os.path.dirname(os.path.abspath(__file__))
        args = ["git", "-C", git_dir, "rev-parse", "--abbrev-ref", "HEAD"]
        branch = subprocess.check_output(args).strip().decode()
    except subprocess.CalledProcessError:
        # probably not in git repo
        branch = None
    return branch


# from pytorch/ignite:
def apply_to_tensor(input_, func):
    """Apply a function on a tensor or mapping, or sequence of tensors."""
    if isinstance(input_, torch.nn.Module):
        return [apply_to_tensor(c, func) for c in input_.children()]
    elif isinstance(input_, torch.nn.Parameter):
        return func(input_.data)
    elif isinstance(input_, Tensor):
        return func(input_)
    elif isinstance(input_, (str, bytes)):
        return input_
    elif isinstance(input_, collections.Mapping):
        return {k: apply_to_tensor(sample, func) for k, sample in input_.items()}
    elif isinstance(input_, collections.Iterable):
        return [apply_to_tensor(sample, func) for sample in input_]
    elif input_ is None:
        return input_
    else:
        return input_


def detach_hidden(hidden: Any) -> Any:
    """Cut backpropagation graph.
    Auxillary function to cut the backpropagation graph by detaching the hidden
    vector.
    """
    return apply_to_tensor(hidden, Tensor.detach)


def download_file(url: str, download_dir: str, extract: bool = False):
    import shutil
    import zipfile

    import requests

    local_filename = url.split("/")[-1]
    local_filename = os.path.join(download_dir, local_filename)
    with requests.get(url, stream=True) as r:
        if r.status_code >= 400:
            logger.error(f"Error downloading file {url} ({r.status_code}): {r.reason}")
            exit(1)
        with open(local_filename, "wb") as f:
            shutil.copyfileobj(r.raw, f)
    if extract:
        if os.path.splitext(local_filename)[1] != ".zip":
            logger.error("File not supported. Cannot extract.")
            exit(1)

        with zipfile.ZipFile(local_filename) as zf:
            zf.extractall(download_dir)
        os.remove(local_filename)

    return local_filename


def get_cache_dir():
    try:
        from appdirs import user_cache_dir

        return user_cache_dir("DeepFilterNet")
    except ImportError:
        import sys

        if sys.platform == "linux":
            return os.path.expanduser("~/.cache/DeepFilterNet/")
        else:
            raise ValueError(
                "Could not get cache dir. Please install `appdirs` via `pip install appdirs`"
            )
