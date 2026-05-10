import argparse
from collections import OrderedDict
import filecmp
import os
import random
import re
import shutil
import signal
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchaudio
import wandb
from tqdm import tqdm
from loguru import logger
from torch import Tensor, nn, optim
import torch.nn.functional as F
from torch.autograd.anomaly_mode import set_detect_anomaly
from torch.autograd.grad_mode import set_grad_enabled
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.types import Number

from df.checkpoint import check_patience, load_model, read_cp, write_cp
from df.config import Csv, config
from df.deepfilternet_features import FeatureExtractor
from df.df_utils import (
    as_complex,
    as_real,
    check_finite_module,
    check_manual_seed,
    detach_hidden,
    find_last_checkpoint,
    get_host,
    get_local_rank,
    get_norm_alpha,
    get_rank,
    is_distributed,
    is_main_process,
    load_dereverb_targets,
    make_np,
)
from df.logger import init_logger, log_metrics, log_model_summary
from df.loss import Istft, Loss
from df.lr import cosine_scheduler
from df.fast_validation_metric import FastZimtohrliMetric, get_fast_validation_metric_from_config
from df.model import ModelParams
from df.modules import get_device
from libdf import DF
from libdfdata import PytorchDataLoader as DataLoader

audio_ml_home = os.getenv("audio_ml_home")
audio_ml = os.path.join(audio_ml_home, "audio_ml")
sys.path.append(audio_ml)

from df.scripts.check_hdf5_training_data import (
    check_hdf5_in_config_file,
    validate_hdf5_directory,
)

# S3 stubs — AWS operations not used in local/VoiceBank training
def aws_sync_s3(*args, **kwargs): pass
def check_folder_exists(*args, **kwargs): return False
def copy_model_to_bucket(*args, **kwargs): pass

should_stop = False
spot_interrupted = False
debug = False
log_timings = False
state: Optional[DF] = None
istft: Optional[nn.Module]
MAX_NANS = 50


@logger.catch
def main():
    global should_stop, spot_interrupted, debug, state, log_timings

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--host-batchsize-config",
        "-b",
        type=str,
        default=None,
        help="Path to a host specific batch size config.",
    )
    parser.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Logger verbosity. Can be one of (trace, debug, info, error, none)",
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-debug", action="store_false", dest="debug")
    # Use this parameter in case you want to update the config file of the model
    # Now, we can only update the model's config via the branch we are working on, so
    # this parameter allows to override the model's config from the branch's config.ini
    parser.add_argument(
        "--config_override",
        default=False,
        action="store_true",
        help="Override config from dual_stage/config/config.ini to model's folder",
    )
    parser.add_argument(
        "--checkpoint-interval-min",
        type=float,
        default=0.0,
        help="Save mid-epoch checkpoint every N minutes. 0 = disabled.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.ini. Overrides the default audio_ml config path.",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        dest="base_dir_override",
        help="Model output directory. Overrides the default audio_ml/models/<name> path.",
    )
    args = parser.parse_args()

    config_file = args.config if args.config else os.path.join(
        audio_ml,
        "library",
        "dual_stage",
        "config",
        "config.ini",
    )
    config.load(config_file, config_must_exist=True)

    if is_distributed():
        torch.distributed.init_process_group(backend="nccl")
        torch.cuda.set_device(get_local_rank())

    model_name = config(
        "model_name",
        None,
        str,
        section="train",
    )

    if args.base_dir_override:
        args.base_dir = args.base_dir_override
    else:
        args.base_dir = os.path.join(
            audio_ml,
            "models",
            model_name,
        )

    run_id = os.environ.get("TRAINING_RUN_ID")
    s3_check_path = os.path.join(
        "models",
        model_name.split("_")[0] + "_models",
        model_name,
        *(["checkpoints", run_id] if run_id else []),
    )
    # check if model folder exists on S3
    if check_folder_exists(
        s3_check_path,
        s3_bucket_name="vcaudiomlteambucket",
    ):
        raise ValueError(
            (
                "Model " + model_name + " already exists on S3, hence cannot be trained further!",
                "Change the name of your model",
            )
        )

    os.makedirs(
        args.base_dir,
        exist_ok=True,
    )

    if not os.path.exists(
        os.path.join(
            args.base_dir,
            "config.ini",
        )
    ):
        shutil.copyfile(
            config_file,
            os.path.join(args.base_dir, "config.ini"),
        )

    # this checks if the config file doesn't match in the model folder and
    # the branch, when config_override is not activated.
    if (
        not filecmp.cmp(
            config_file,
            os.path.join(args.base_dir, "config.ini"),
        )
        and args.config_override == False
    ):
        raise ValueError(
            (
                f"Config {config_file} does not match \n "
                f"{os.path.join(args.base_dir, 'config.ini')}"
                "Allow --config_override=True to update model's config",
                "Make sure you edit the config inside dual_stage/config/config.ini, and not the model's config directly!",
            )
        )
    elif (
        not filecmp.cmp(
            config_file,
            os.path.join(args.base_dir, "config.ini"),
        )
        and args.config_override
    ):
        shutil.copyfile(
            config_file,
            os.path.join(args.base_dir, "config.ini"),
        )

    checkpoint_dir = os.path.join(
        args.base_dir,
        "checkpoints",
    )
    os.makedirs(
        checkpoint_dir,
        exist_ok=True,
    )

    # if we are finetuning the base_dir model with some other model,
    # follow this logic
    if config("finetuning", False, bool, section="finetuning"):
        finetune_model_name = config(
            "finetune_on_model_name",
            None,
            str,
            section="finetuning",
        )
        epoch_to_finetune_from = config(
            "epoch_to_finetune_from",
            -1,
            int,
            section="finetuning",
        )
        finetune_model_base_dir = os.path.join(
            audio_ml,
            "models",
            finetune_model_name,
        )
        # check if the model already exists locally, if not, request from S3
        if not os.path.exists(finetune_model_base_dir):
            print(finetune_model_base_dir + " not found locally, requesting from S3..")
            s3_model_path = os.path.join(
                "models",
                finetune_model_name.split("_")[0] + "_models",
                finetune_model_name,
            )
            # check if model folder exists on S3
            if check_folder_exists(
                s3_model_path,
                s3_bucket_name="vcaudiomlteambucket",
            ):
                aws_sync_s3(
                    s3_folder=s3_model_path,
                    local_folder=finetune_model_base_dir,
                    direction="s3_to_local",
                )
            else:
                raise ValueError(("Finetuning model " + finetune_model_name + " not found on S3!"))
        # get the highest checkpoint for the finetuning model
        finetune_checkpoint_epoch_number, finetune_checkpoint_name = find_last_checkpoint(
            os.path.join(
                finetune_model_base_dir,
                "checkpoints",
            ),
            find_only_best_model=True,
        )
        save_checkpoint_name = finetune_checkpoint_name
        if epoch_to_finetune_from > 0:
            finetune_checkpoint_epoch_number = epoch_to_finetune_from
            save_checkpoint_name = "model_" + str(epoch_to_finetune_from) + ".ckpt.best"

        current_highest_epoch_number, _ = find_last_checkpoint(
            os.path.join(
                args.base_dir,
                "checkpoints",
            ),
        )

        # if the last epoch number of current model is already bigger than
        # the finetuning model's finetune_checkpoint_epoch_number, finetuning
        # model cannot be used, hence raise an error
        if current_highest_epoch_number > finetune_checkpoint_epoch_number:
            if args.resume:
                # Finetuning already applied in a prior run; the checkpoint was
                # copied before training started. Simply resume from the existing
                # checkpoint — no copy needed.
                print(
                    f"Finetuning already applied (current epoch {current_highest_epoch_number} "
                    f"> finetune epoch {finetune_checkpoint_epoch_number}). "
                    "Resuming training from existing checkpoint."
                )
            else:
                raise ValueError(
                    (
                        "Finetuning turned on, but won't be utilized. Fix the error!",
                        "Finetuning epoch number is " + str(finetune_checkpoint_epoch_number),
                        "Current highest epoch in the base_dir is " + str(current_highest_epoch_number),
                    )
                )
        else:
            # copy the finetuning model checkpoint in the current model folder,
            # to start training from that point on
            shutil.copyfile(
                os.path.join(
                    finetune_model_base_dir,
                    "checkpoints",
                    finetune_checkpoint_name,
                ),
                os.path.join(
                    args.base_dir,
                    "checkpoints",
                    save_checkpoint_name,
                ),
            )

    summary_dir = os.path.join(args.base_dir, "summaries")
    os.makedirs(summary_dir, exist_ok=True)
    debug = args.debug
    if args.log_level is not None:
        if debug and args.log_level.lower() != "debug":
            raise ValueError("Either specify debug or a manual log level")
        log_level = args.log_level
    else:
        log_level = "DEBUG" if debug else "INFO"
    init_logger(
        file=os.path.join(args.base_dir, "train.log"),
        level=log_level,
        model=args.base_dir,
    )
    seed = config("SEED", 42, int, section="train")
    check_manual_seed(seed)
    logger.info("Running on device {}".format(get_device()))

    # Reading the dataset name from the config file, if not defined 20240517_df_pretrained_data is used
    dataset_name = config("dataset_name", "20240517_df_pretrained_data", section="train")

    # Initialize WandB
    wandb_enabled = config("WANDB_ENABLED", True, bool, section="train")
    if wandb_enabled and is_main_process():
        wandb_project = config("WANDB_PROJECT", "dual-stage-training", str, section="train")
        wandb_entity = config("WANDB_ENTITY", None, str, section="train")

        p = ModelParams()
        bs = config("BATCH_SIZE", 1, int, section="train")
        bs_eval = config("BATCH_SIZE_EVAL", 0, int, section="train")
        max_epochs = config("MAX_EPOCHS", 10, int, section="train")

        # Collect all config for WandB
        wandb_config = {
            # Model
            "model": config("model", "deepfilternet2", section="train"),
            "model_name": model_name,
            "dataset_name": dataset_name,
            # Training
            "batch_size": bs,
            "batch_size_eval": bs_eval if bs_eval > 0 else bs,
            "max_epochs": max_epochs,
            "seed": seed,
            "num_workers": config("NUM_WORKERS", 4, int, section="train"),
            # Optimizer
            "learning_rate": config("LR", 1e-3, float, section="optim"),
            "optimizer": config("optimizer", "adamw", str, section="optim"),
            "weight_decay": config("weight_decay", 1e-12, float, section="optim"),
            # Audio params
            "sr": p.sr,
            "fft_size": p.fft_size,
            "hop_size": p.hop_size,
            "nb_erb": p.nb_erb,
            # Loss weights
            "spectralloss_factor": config("factor_magnitude", 0, float, section="spectralloss"),
            "multiresspecloss_factor": config("factor", 0, float, section="multiresspecloss"),
            "model_as_loss_factor": config("factor", 0, float, section="model_as_loss"),
            "localsnrloss_factor": config("factor", 0, float, section="localsnrloss"),
        }

        # Use TRAINING_RUN_ID env var if available (set by launch script), else generate timestamp
        from datetime import datetime
        if run_id:
            wandb_run_id = f"{model_name}_{run_id}".replace("/", "_").replace(" ", "_")
            wandb_run_name = f"{model_name}_{run_id}"
        else:
            timestamp = datetime.now().strftime("%y%m%d_%H%M")
            wandb_run_id = f"{model_name}_{timestamp}".replace("/", "_").replace(" ", "_")
            wandb_run_name = f"{model_name}_{timestamp}"

        wandb.init(
            project=wandb_project,
            entity=wandb_entity if wandb_entity else None,
            id=wandb_run_id,
            name=wandb_run_name,
            config=wandb_config,
            dir=args.base_dir,
            resume="allow",  # Resume existing run if ID matches, create new otherwise
        )
        logger.info(f"WandB initialized: {wandb.run.url} (id={wandb_run_id}, resumed={wandb.run.resumed})")

    # Store wandb_enabled for use in log_metrics
    import builtins
    builtins.WANDB_ENABLED = wandb_enabled
    # Locally dataset should be stored in data_filepath
    # While on AWS it should be stored in /datasets folder on the SSD drive (/opt/dlami/nvme/datasets)
    if sys.platform == "darwin":
        data_dir = os.path.join(os.getenv("data_filepath"), dataset_name)
    elif sys.platform == "linux":
        data_dir = os.path.join("/opt/dlami/nvme/datasets", dataset_name)

    # Dataset config file dataset.cfg should be stored within the dataset folder
    # No need to allow to specify this path individually
    data_config_filepath = os.path.join(data_dir, "dataset.cfg")
    if not os.path.isfile(data_config_filepath):
        raise FileNotFoundError("Dataset config not found at {}".format(data_config_filepath))
    if not os.path.isdir(data_dir):
        NotADirectoryError("Data directory not found at {}".format(data_dir))
    hdf5_validated_marker = os.path.join(data_dir, ".hdf5_validated")
    if os.path.isfile(hdf5_validated_marker):
        logger.info("HDF5 validation marker found — skipping re-validation (data unchanged)")
    else:
        check_hdf5_in_config_file(data_dir=data_dir, config_file_path=data_config_filepath)
        validate_hdf5_directory(directory_path=data_dir)
        with open(hdf5_validated_marker, "w") as f:
            f.write("validated\n")

    # Maybe update batch size
    if args.host_batchsize_config is not None:
        try:
            sys.path.append(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            )
            from scripts.set_batch_size import main as set_batch_size  # type: ignore

            key = get_host() + "_" + config.get("model", section="train")
            key += "_" + config.get("fft_size", section="df")
            set_batch_size(config_file, args.host_batchsize_config, host_key=key)
            config.load(config_file, allow_reload=True)  # Load again
        except Exception as e:
            logger.error(f"Could not apply host specific batch size config: {str(e)}")

    signal.signal(signal.SIGUSR1, get_sigusr1_handler(args.base_dir))
    signal.signal(signal.SIGTERM, get_sigterm_handler())

    p = ModelParams()
    state = DF(
        sr=p.sr,
        fft_size=p.fft_size,
        hop_size=p.hop_size,
        nb_bands=p.nb_erb,
        min_nb_erb_freqs=p.min_nb_freqs,
    )
    mask_only: bool = config("MASK_ONLY", False, bool, section="train")
    train_df_only: bool = config("DF_ONLY", False, bool, section="train")
    jit = config("JIT", False, cast=bool, section="train")
    model, epoch = load_model(
        checkpoint_dir if args.resume else None,
        state,
        jit=False,
        mask_only=mask_only,
        train_df_only=train_df_only,
    )

    model_as_loss_weight = config(
        "FACTOR",
        0,
        float,
        section="model_as_loss",
    )

    deepfilternet_feature_extractor_train_data = None
    deepfilternet_feature_extractor_validation_data = None
    if model_as_loss_weight > 0.0:
        for param in model.enc.parameters():
            param.requires_grad = False
        sampling_rate = config(
            "SR",
            32000,
            int,
            section="df",
        )
        nb_bands = config(
            "NB_ERB",
            32,
            int,
            section="df",
        )
        min_nb_freqs = config(
            "MIN_NB_ERB_FREQS",
            2,
            int,
            section="df",
        )
        hop_size = config(
            "HOP_SIZE",
            320,
            int,
            section="df",
        )
        fft_size = config(
            "FFT_SIZE",
            640,
            int,
            section="df",
        )
        erb_widths = state.erb_widths()

        deepfilternet_feature_extractor_train_data = FeatureExtractor(
            erb_widths=erb_widths,
            sr=sampling_rate,
            nb_bands=nb_bands,
            min_nb_freqs=min_nb_freqs,
            hop_size=hop_size,
            fft_size=fft_size,
            device=torch.device("cuda"),
        )

    # for multi-gpu
    # in case we load a DDP model checkpoint to a non-DDP model
    if is_distributed():
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[get_local_rank()], find_unused_parameters=True
        )
    elif config("data_parallel", False, bool, section="train"):
        model = convert_model_to_data_parallel(model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    use_compile: bool = config("USE_COMPILE", False, bool, section="train")
    if use_compile:
        logger.info("Compiling model with torch.compile (first batch will be slow)...")
        model = torch.compile(model)

    bs: int = config("BATCH_SIZE", 1, int, section="train")
    bs_eval: int = config("BATCH_SIZE_EVAL", 0, int, section="train")
    bs_eval = bs_eval if bs_eval > 0 else bs
    overfit = config("OVERFIT", False, bool, section="train")
    log_timings = config("LOG_TIMINGS", False, bool, section="train", save=False)

    label_drr, label_offset, label_rt60 = load_dereverb_targets(config)

    dataloader = DataLoader(
        ds_dir=data_dir,
        ds_config=data_config_filepath,
        sr=p.sr,
        batch_size=bs,
        batch_size_eval=bs_eval,
        num_workers=config("NUM_WORKERS", 4, int, section="train"),
        pin_memory=get_device().type == "cuda",
        max_len_s=config("MAX_SAMPLE_LEN_S", 5.0, float, section="train"),
        fft_size=p.fft_size,
        hop_size=p.hop_size,
        nb_erb=p.nb_erb,
        nb_spec=p.nb_df,
        norm_alpha=get_norm_alpha(log=False),
        p_reverb=config("p_reverb_speech", 0.0, float, section="distortion"),
        p_bw_ext=config("p_bandwidth_ext", 0.0, float, section="distortion"),
        p_clipping=config("p_clipping", 0.0, float, section="distortion"),
        p_zeroing=config("p_zeroing", 0.0, float, section="distortion"),
        p_air_absorption=config("p_air_absorption", 0.0, float, section="distortion"),
        p_interfer_sp=config("p_interfer_sp", 0.0, float, section="distortion"),
        prefetch=config("NUM_PREFETCH_BATCHES", 32, int, section="train"),
        overfit=overfit,
        seed=seed,
        min_nb_erb_freqs=p.min_nb_freqs,
        log_timings=log_timings,
        global_sampling_factor=config("GLOBAL_DS_SAMPLING_F", 1.0, float, section="train"),
        snrs=config("DATALOADER_SNRS", [-5, 0, 5, 10, 20, 40], Csv(int), section="train"),  # type: ignore
        gains=config("DATALOADER_GAINS", [-6, 0, 6], Csv(int), section="train"),  # type: ignore
        log_level=log_level,
    )

    # Batch size scheduling limits the batch size for the first epochs. It will increase the batch
    # size during training as specified. Used format is a comma separated list containing
    # epoch/batch size tuples where each tuple is separated via '/':
    # '<epoch>/<batch_size>,<epoch>/<batch_size>,<epoch>/<batch_size>'
    # The first epoch has to be 0, later epoch may modify the batch size as specified.
    # This only applies to training batch size.
    batch_size_scheduling: List[str] = config("BATCH_SIZE_SCHEDULING", [], Csv(str), section="train")  # type: ignore
    scheduling_bs = bs
    prev_scheduling_bs = bs
    if len(batch_size_scheduling) > 0:
        batch_size_scheduling = [
            (int(bs[0]), int(bs[1])) for bs in (bs.split("/") for bs in batch_size_scheduling)
        ]
        assert batch_size_scheduling[0][0] == 0  # First epoch must be 0
        logger.info("Running with learning rate scheduling")

    max_epochs = config("MAX_EPOCHS", 10, int, section="train")
    assert epoch >= 0
    opt = load_opt(
        checkpoint_dir if args.resume else None,
        model,
        mask_only,
        train_df_only,
    )
    MIDEPOCH_CP = os.path.join(checkpoint_dir, "model_midepoch.pt")
    if args.resume and args.checkpoint_interval_min > 0 and os.path.exists(MIDEPOCH_CP):
        mid = torch.load(MIDEPOCH_CP, map_location="cpu")
        if mid["epoch"] >= epoch:
            model_to_load = model.module if is_distributed() else model
            model_to_load.load_state_dict(mid["model"])
            opt.load_state_dict(mid["optimizer"])
            epoch = mid["epoch"]
            logger.info(f"Resumed from mid-epoch checkpoint at epoch {epoch}")
    lrs = setup_lrs(len(dataloader))
    wds = setup_wds(len(dataloader))
    if not args.resume and os.path.isfile(os.path.join(checkpoint_dir, ".patience")):
        os.remove(os.path.join(checkpoint_dir, ".patience"))
    try:
        log_model_summary(model, verbose=args.debug)
    except Exception as e:
        logger.warning(f"Failed to print model summary: {e}")
    if jit:
        # Load as jit after log_model_summary
        model = torch.jit.script(model)

    # Validation optimization target. Used for early stopping and selecting best checkpoint
    val_criteria = []
    val_criteria_type = config("VALIDATION_CRITERIA", "loss", section="train")  # must be in metrics
    val_criteria_rule = config("VALIDATION_CRITERIA_RULE", "min", section="train")
    val_criteria_rule = val_criteria_rule.replace("less", "min").replace("more", "max")
    patience = config("EARLY_STOPPING_PATIENCE", 5, int, section="train")

    losses = setup_losses()
    # Enable lightweight per-batch component loss tracking when WandB is active
    losses.store_component_losses = wandb_enabled

    # MetricGAN discriminator setup
    metricgan_factor = config("factor", 0.0, float, section="metricgan")
    metricgan_discriminator = None
    metricgan_disc_opt = None
    metricgan_historical_set = OrderedDict()
    metricgan_warmup_epochs = 0
    metricgan_disc_epochs_done = 0
    if metricgan_factor > 0:
        from df.metric_discriminator import create_metric_discriminator
        metricgan_discriminator = create_metric_discriminator(config)
        if metricgan_discriminator is not None:
            metricgan_discriminator = metricgan_discriminator.to(get_device())
            disc_lr = config("discriminator_lr", 5e-4, float, section="metricgan")
            metricgan_warmup_epochs = config("warmup_epochs", 1, int, section="metricgan")
            assert metricgan_warmup_epochs >= 1, (
                f"MetricGAN warmup_epochs must be >= 1 (got {metricgan_warmup_epochs}). "
                "The discriminator needs at least 1 epoch of training before its predictions "
                "can be used as a generator loss signal."
            )
            metricgan_disc_opt = optim.Adam(metricgan_discriminator.parameters(), lr=disc_lr)
            # Set discriminator reference in loss module (frozen during generator training)
            losses.metricgan_discriminator = metricgan_discriminator
            # Freeze discriminator weights for generator training
            for param in metricgan_discriminator.parameters():
                param.requires_grad = False
            logger.info(f"MetricGAN enabled: factor={metricgan_factor}, lr={disc_lr}, warmup={metricgan_warmup_epochs}")

    # Fast validation metric (uses raw C++ pyohrli, no autodiff)
    # This is much faster than DifferentiableZimtohrli for validation
    fast_val_metric = get_fast_validation_metric_from_config(config)

    # Save ref to original ZimtohrliLoss module BEFORE any torch.compile wrapping.
    # torch.compile returns a wrapper; attribute writes on the wrapper don't reach
    # the original module's forward (self.sub_batch_size). Always use _zimt_module
    # for the validation sub_batch override.
    _zimt_module = losses.zimtohrli_loss
    use_compile_zimtohrli: bool = config("USE_COMPILE_ZIMTOHRLI", False, bool, section="train")
    if use_compile_zimtohrli and losses.zimtohrli_loss is not None:
        logger.info("Compiling ZimtohrliLoss with torch.compile (first batch will be slow)...")
        losses.zimtohrli_loss = torch.compile(losses.zimtohrli_loss)
    val_sub_batch: int = config("VALIDATION_SUB_BATCH_SIZE", 0, int, section="zimtohrliloss")

    if config("START_EVAL", False, cast=bool, section="train"):
        if model_as_loss_weight > 0.0:
            deepfilternet_feature_extractor_validation_data = FeatureExtractor(
                erb_widths=erb_widths,
                sr=sampling_rate,
                nb_bands=nb_bands,
                min_nb_freqs=min_nb_freqs,
                hop_size=hop_size,
                fft_size=fft_size,
                device=torch.device("cuda"),
            )
        if val_sub_batch > 0 and _zimt_module is not None:
            _orig_sb = _zimt_module.sub_batch_size
            _zimt_module.sub_batch_size = val_sub_batch
        val_result = run_epoch(
            model=model,
            epoch=epoch - 1,
            loader=dataloader,
            split="valid",
            opt=opt,
            losses=losses,
            summary_dir=summary_dir,
            deepfilternet_feature_extractor=deepfilternet_feature_extractor_validation_data,
            fast_val_metric=fast_val_metric,
        )
        if val_sub_batch > 0 and _zimt_module is not None:
            _zimt_module.sub_batch_size = _orig_sb
        metrics = {"loss": val_result["loss"]}
        metrics.update({n: torch.mean(torch.stack(vals)).item() for n, vals in losses.get_summaries()})
        if "fast_zimt" in val_result:
            metrics["FastZimtohrli"] = val_result["fast_zimt"]
        log_metrics(f"[{epoch - 1}] [valid]", metrics)
    losses.reset_summaries()
    # Save default values to disk
    config.save(os.path.join(args.base_dir, "config.ini"))
    for epoch in range(epoch, max_epochs):
        if len(batch_size_scheduling) > 0:
            # Get current batch size
            for e, b in batch_size_scheduling:
                if e <= epoch:
                    # Update bs, but don't go higher than the batch size specified in the config
                    scheduling_bs = min(b, bs)
            if prev_scheduling_bs != scheduling_bs:
                logger.info(f"Batch scheduling | Setting batch size to {scheduling_bs}")
                dataloader.set_batch_size(scheduling_bs, "train")
                # Update lr/wd scheduling since dataloader len changed
                lrs = setup_lrs(len(dataloader))
                wds = setup_wds(len(dataloader))
                prev_scheduling_bs = scheduling_bs
        # Prepare inline disc training config if MetricGAN is active
        disc_train_cfg = None
        if metricgan_discriminator is not None and metricgan_disc_opt is not None:
            disc_train_cfg = {
                "discriminator": metricgan_discriminator,
                "disc_opt": metricgan_disc_opt,
                "model_params": ModelParams(),
                "disc_num_batches": config("disc_num_batches", 500, int, section="metricgan"),
                "pesq_workers": config("pesq_workers", 12, int, section="metricgan"),
                "historical_set": metricgan_historical_set,
                "max_history_samples": config("max_history_samples", 2048, int, section="metricgan"),
                "disc_sub_batch_size": config("disc_sub_batch_size", 0, int, section="metricgan"),
            }

        train_result = run_epoch(
            model=model,
            epoch=epoch,
            loader=dataloader,
            split="train",
            opt=opt,
            losses=losses,
            summary_dir=summary_dir,
            deepfilternet_feature_extractor=deepfilternet_feature_extractor_train_data,
            lr_scheduler_values=lrs,
            wd_scheduler_values=wds,
            midepoch_cp=MIDEPOCH_CP if args.checkpoint_interval_min > 0 else None,
            checkpoint_interval_min=args.checkpoint_interval_min,
            disc_training=disc_train_cfg,
        )

        # Unpack train result (may be float or dict with disc metrics)
        if isinstance(train_result, dict):
            train_loss = train_result["loss"]
            if wandb_enabled and is_main_process():
                disc_metrics = {}
                if "disc_loss" in train_result:
                    disc_metrics["discriminator_loss"] = train_result["disc_loss"]
                if "disc_pesq_corr" in train_result:
                    disc_metrics["discriminator_pesq_correlation"] = train_result["disc_pesq_corr"]
                if disc_metrics:
                    wandb.log(disc_metrics, commit=False)
        else:
            train_loss = train_result

        # MetricGAN: historical replay + warmup tracking
        if metricgan_discriminator is not None and metricgan_disc_opt is not None:
            # Historical replay at epoch end
            history_portion = config("history_portion", 0.2, float, section="metricgan")
            if metricgan_historical_set and history_portion > 0:
                hist_keys = list(metricgan_historical_set.keys())
                n_hist = max(1, int(len(hist_keys) * history_portion))
                rng_hist = np.random.RandomState(epoch)
                selected = rng_hist.choice(hist_keys, size=min(n_hist, len(hist_keys)), replace=False)
                logger.info(f"[{epoch}] Discriminator historical replay ({len(selected)} samples)...")
                for param in metricgan_discriminator.parameters():
                    param.requires_grad = True
                metricgan_discriminator.train()
                for uid in selected:
                    entry = metricgan_historical_set[uid]
                    disc_input = entry["disc_input"].unsqueeze(0).to(get_device())
                    score = torch.tensor([[entry["score"]]], device=get_device())
                    pred = metricgan_discriminator(disc_input)
                    loss = F.mse_loss(pred, score)
                    metricgan_disc_opt.zero_grad()
                    loss.backward()
                    clip_grad_norm_(metricgan_discriminator.parameters(), 1.0)
                    metricgan_disc_opt.step()
                for param in metricgan_discriminator.parameters():
                    param.requires_grad = False
                metricgan_discriminator.eval()

            # Enable MetricGAN generator loss after warmup epochs
            metricgan_disc_epochs_done += 1
            if not losses.metricgan_enabled and metricgan_disc_epochs_done >= metricgan_warmup_epochs:
                losses.metricgan_enabled = True
                logger.info(f"MetricGAN discriminator warmup complete ({metricgan_disc_epochs_done} epochs), enabling generator loss")
        metrics = {"loss": train_loss}
        try:
            metrics["lr"] = opt.param_groups[0]["lr"]
        except AttributeError:
            pass
        if debug or wandb_enabled:
            metrics.update(
                {n: torch.mean(torch.stack(vals)).item() for n, vals in losses.get_summaries()}
            )
        if is_main_process():
            log_metrics(f"[{epoch}] [train]", metrics)
        model_to_save = model.module if is_distributed() else model
        if is_main_process():
            write_cp(model_to_save, "model", checkpoint_dir, epoch + 1)
            write_cp(opt, "opt", checkpoint_dir, epoch + 1)
            if args.checkpoint_interval_min > 0 and os.path.exists(MIDEPOCH_CP):
                os.remove(MIDEPOCH_CP)
                logger.info(f"Mid-epoch checkpoint removed (superseded by epoch {epoch + 1} checkpoint)")
        losses.reset_summaries()
        if model_as_loss_weight > 0.0:
            deepfilternet_feature_extractor_validation_data = FeatureExtractor(
                erb_widths=erb_widths,
                sr=sampling_rate,
                nb_bands=nb_bands,
                min_nb_freqs=min_nb_freqs,
                hop_size=hop_size,
                fft_size=fft_size,
                device=torch.device("cuda"),
            )
        if val_sub_batch > 0 and _zimt_module is not None:
            _orig_sb = _zimt_module.sub_batch_size
            _zimt_module.sub_batch_size = val_sub_batch
        val_result = run_epoch(
            model=model,
            epoch=epoch,
            loader=dataloader,
            split="valid",
            opt=opt,
            losses=losses,
            summary_dir=summary_dir,
            deepfilternet_feature_extractor=deepfilternet_feature_extractor_validation_data,
            collect_audio_samples=wandb_enabled,
            fast_val_metric=fast_val_metric,
        )
        if val_sub_batch > 0 and _zimt_module is not None:
            _zimt_module.sub_batch_size = _orig_sb
        # Log audio samples to WandB (rank 0 only)
        audio_samples = val_result.get("audio_samples", [])
        if audio_samples and wandb_enabled and is_main_process():
            from df.logger import log_audio_samples_to_wandb
            p = ModelParams()
            log_audio_samples_to_wandb(
                epoch=epoch,
                clean_audio=torch.stack([s['clean'] for s in audio_samples]),
                noisy_audio=torch.stack([s['noisy'] for s in audio_samples]),
                enhanced_audio=torch.stack([s['enhanced'] for s in audio_samples]),
                sample_rate=p.sr,
                n_samples=len(audio_samples),
                fft_size=p.fft_size,
                hop_size=p.hop_size,
            )
        metrics = {"loss": val_result["loss"]}
        metrics.update({n: torch.mean(torch.stack(vals)).item() for n, vals in losses.get_summaries()})
        if "fast_zimt" in val_result:
            metrics["FastZimtohrli"] = val_result["fast_zimt"]
        val_criteria = metrics[val_criteria_type]
        if is_main_process():
            write_cp(
                model_to_save, "model", checkpoint_dir, epoch + 1, metric=val_criteria, cmp=val_criteria_rule
            )
            log_metrics(f"[{epoch}] [valid]", metrics)
            should_continue = check_patience(
                checkpoint_dir,
                max_patience=patience,
                new_metric=val_criteria,
                cmp=val_criteria_rule,
                raise_=False,
            )
        else:
            should_continue = True
        if is_distributed():
            _sc = torch.tensor(int(should_continue), device=f"cuda:{get_local_rank()}")
            torch.distributed.broadcast(_sc, src=0)
            should_continue = bool(_sc.item())
        if not should_continue:
            break
        if should_stop:
            if spot_interrupted:
                logger.warning("Stopping training due to spot interruption")
                if wandb_enabled and wandb.run is not None and is_main_process():
                    wandb.log({"event/spot_interrupted": 1}, commit=True)
                    wandb.finish(exit_code=1)
            else:
                logger.info("Stopping training due to timeout")
            exit(0)
        losses.reset_summaries()
    model, epoch = load_model(
        checkpoint_dir,
        state,
        jit=jit,
        epoch="best",
        mask_only=mask_only,
        train_df_only=train_df_only,
    )
    deepfilternet_feature_extractor_test_data = None
    if model_as_loss_weight > 0.0:
        deepfilternet_feature_extractor_test_data = FeatureExtractor(
            erb_widths=erb_widths,
            sr=sampling_rate,
            nb_bands=nb_bands,
            min_nb_freqs=min_nb_freqs,
            hop_size=hop_size,
            fft_size=fft_size,
            device=torch.device("cuda"),
        )
    if val_sub_batch > 0 and _zimt_module is not None:
        _orig_sb = _zimt_module.sub_batch_size
        _zimt_module.sub_batch_size = val_sub_batch
    test_result = run_epoch(
        model=model,
        epoch=epoch,
        loader=dataloader,
        split="test",
        opt=opt,
        losses=losses,
        summary_dir=summary_dir,
        deepfilternet_feature_extractor=deepfilternet_feature_extractor_test_data,
        fast_val_metric=fast_val_metric,
    )
    if val_sub_batch > 0 and _zimt_module is not None:
        _zimt_module.sub_batch_size = _orig_sb
    metrics: Dict[str, Number] = {"loss": test_result["loss"]}
    metrics.update({n: torch.mean(torch.stack(vals)).item() for n, vals in losses.get_summaries()})
    if "fast_zimt" in test_result:
        metrics["FastZimtohrli"] = test_result["fast_zimt"]
    if is_main_process():
        log_metrics(f"[{epoch}] [test]", metrics)

    if sys.platform == "linux" and is_main_process():
        copy_model_to_bucket(
            os.path.basename(args.base_dir),
            model_dir=os.path.dirname(args.base_dir),
        )

    # Finish WandB run
    if wandb_enabled and wandb.run is not None and is_main_process():
        wandb.finish()

    if is_distributed():
        torch.distributed.destroy_process_group()

    logger.info("Finished training")


def run_epoch(
    model: nn.Module,
    epoch: int,
    loader: DataLoader,
    split: str,
    opt: optim.Optimizer,
    losses: Loss,
    summary_dir: str,
    deepfilternet_feature_extractor: Optional[nn.Module] = None,
    lr_scheduler_values: Optional[np.ndarray] = None,
    wd_scheduler_values: Optional[np.ndarray] = None,
    collect_audio_samples: bool = False,
    fast_val_metric: Optional[FastZimtohrliMetric] = None,
    midepoch_cp: Optional[str] = None,
    checkpoint_interval_min: float = 0.0,
    disc_training: Optional[dict] = None,
) -> float:

    global debug
    log_freq = config("LOG_FREQ", cast=int, default=100, section="train")
    bs = loader.get_batch_size(split)
    logger.info("Start {} epoch {} with batch size {}".format(split, epoch, bs))

    detect_anomaly: bool = config("DETECT_ANOMALY", False, bool, section="train")
    if detect_anomaly:
        logger.info("Running with autograd profiling")
    use_amp: bool = config("USE_AMP", False, bool, section="train")
    dev = get_device()
    amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    l_mem = []
    fast_zimt_distances = []  # For fast validation metric
    audio_samples = []  # For WandB audio logging
    max_audio_samples = 5 if collect_audio_samples else 0
    is_train = split == "train"
    model.train(mode=is_train)
    losses.store_losses = debug or not is_train
    max_steps = loader.len(split) - 1
    if is_train and is_distributed():
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        seed = epoch * world_size + get_rank()
    else:
        seed = epoch if is_train else 42
    n_nans = 0
    start_steps = epoch * loader.len(split)

    # Inline discriminator training: pre-select batch indices for disc updates
    disc_selected_indices = None
    disc_losses_epoch = []
    disc_pred_scores = []
    disc_true_scores = []
    if disc_training is not None and is_train:
        from df.metric_discriminator import batch_pesq, compute_disc_features
        disc_num = disc_training.get("disc_num_batches", 500)
        if disc_num > 0 and disc_num < max_steps:
            _rng = np.random.RandomState(epoch + 7)
            disc_selected_indices = set(_rng.choice(max_steps, size=min(disc_num, max_steps), replace=False))
        else:
            disc_selected_indices = set(range(max_steps))

    import time as _time
    _t_data_total = 0.0
    _t_compute_total = 0.0
    _t_profile_batches = 0
    _t_batch_start = _time.monotonic()
    _last_midepoch_save = _time.monotonic()

    pbar = tqdm(
        enumerate(loader.iter_epoch(split, seed)),
        total=max_steps,
        desc=f"[{epoch}] {split}",
        unit="batch",
        dynamic_ncols=True,
    )
    for ind_batch, batch in pbar:
        _t_data_end = _time.monotonic()
        _t_data_total += _t_data_end - _t_batch_start
        # The last batch has to be skipped for each epoch because
        # the batch_size is almost always different than what has been
        # set. If this was not the case, code will raise an error.
        # This change is required for the model_as_loss processing.
        if ind_batch == loader.len(split) - 1:
            logger.info("Skipping the last batch")
            continue
        opt.zero_grad()
        it = start_steps + ind_batch  # global training ind_batch
        if lr_scheduler_values is not None or wd_scheduler_values is not None:
            for param_group in opt.param_groups:
                if lr_scheduler_values is not None:
                    param_group["lr"] = lr_scheduler_values[it] * param_group.get("lr_scale", 1)
                if wd_scheduler_values is not None and param_group["weight_decay"] > 0:
                    param_group["weight_decay"] = wd_scheduler_values[it]
        assert batch.feat_spec is not None
        assert batch.feat_erb is not None
        feat_erb = batch.feat_erb.to(dev, non_blocking=True)
        feat_spec = as_real(batch.feat_spec.to(dev, non_blocking=True))
        noisy = batch.noisy.to(dev, non_blocking=True)
        clean = batch.speech.to(dev, non_blocking=True)
        snrs = batch.snr.to(dev, non_blocking=True)
        with set_detect_anomaly(detect_anomaly and is_train), set_grad_enabled(is_train), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            if not is_train:
                input = as_real(noisy).clone()
            else:
                input = as_real(noisy)
            enh, m, lsnr, other = model.forward(
                spec=input,
                feat_erb=feat_erb,
                feat_spec=feat_spec,
            )

            model_as_loss_weight = config("FACTOR", 0, float, section="model_as_loss")
            enhanced_all_features = None
            clean_all_features = None
            if model_as_loss_weight > 0.0:
                enhanced_erb_features, enhanced_spectrogram_features = (
                    deepfilternet_feature_extractor.df_features(
                        as_complex(
                            enh.squeeze(1),
                        )
                    )
                )[1:]
                enhanced_all_features = model.forward(
                    spec=enh,
                    feat_erb=enhanced_erb_features,
                    feat_spec=enhanced_spectrogram_features,
                    intermediate_features=True,
                )

                with torch.no_grad():
                    clean_erb_features, clean_spectrogram_features = (
                        deepfilternet_feature_extractor.df_features(
                            as_complex(
                                clean.squeeze(1),
                            )
                        )
                    )[1:]
                    clean_all_features = model.forward(
                        spec=clean,
                        feat_erb=clean_erb_features,
                        feat_spec=clean_spectrogram_features,
                        intermediate_features=True,
                    )

            try:
                err = losses.forward(
                    clean,
                    noisy,
                    enh,
                    m,
                    lsnr,
                    enhanced_all_features=enhanced_all_features,
                    clean_all_features=clean_all_features,
                    snrs=snrs,
                )
            except Exception as e:
                if "nan" in str(e).lower() or "finite" in str(e).lower():
                    logger.warning("NaN in loss computation: {}. Skipping backward.".format(str(e)))
                    check_finite_module(model)
                    n_nans += 1
                    if n_nans > MAX_NANS:
                        raise e
                    continue
                raise e
            if is_train:
                try:
                    scaler.scale(err).backward()
                    scaler.unscale_(opt)
                    clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                except RuntimeError as e:
                    e_str = str(e)
                    if "nan" in e_str.lower() or "non-finite" in e_str:
                        check_finite_module(model)
                        logger.error(e_str)
                        os.makedirs(os.path.join(summary_dir, "nan"), exist_ok=True)
                        for batch_idx in range(clean.shape[0]):
                            clean_idx = batch.ids[batch_idx].item()
                            summary_write(
                                clean.detach(),
                                noisy.detach(),
                                enh.detach(),
                                batch.snr.detach(),
                                lsnr.detach().float(),
                                os.path.join(summary_dir, "nan"),
                                prefix=split + f"_e{epoch}_i{ind_batch}_b{batch_idx}_ds{clean_idx}",
                                idx=batch_idx,
                            )
                        cleanup(err, noisy, clean, enh, m, feat_erb, feat_spec, batch)
                        n_nans += 1
                        if n_nans > MAX_NANS:
                            raise e
                        continue
                    else:
                        raise e
                scaler.step(opt)
                scaler.update()
            detach_hidden(model)

        # Inline discriminator training for selected batches
        if disc_selected_indices is not None and ind_batch in disc_selected_indices:
            _disc = disc_training["discriminator"]
            _disc_opt = disc_training["disc_opt"]
            _p = disc_training["model_params"]
            _pesq_workers = disc_training.get("pesq_workers", 12)
            _hist = disc_training["historical_set"]
            _max_hist = disc_training.get("max_history_samples", 2048)

            with torch.no_grad():
                enh_td = istft(enh).squeeze(1)
                cln_td = istft(clean).squeeze(1)
                nsy_td = istft(noisy).squeeze(1)

            pesq_enh = batch_pesq(cln_td, enh_td, source_sr=_p.sr, n_jobs=_pesq_workers)
            pesq_noisy = batch_pesq(cln_td, nsy_td, source_sr=_p.sr, n_jobs=_pesq_workers)

            if pesq_enh is not None and pesq_noisy is not None:
                pesq_enh = pesq_enh.to(dev)
                pesq_noisy = pesq_noisy.to(dev)

                clean_spec = compute_disc_features(cln_td, cln_td, source_sr=_p.sr).to(dev)
                enh_spec = compute_disc_features(enh_td, cln_td, source_sr=_p.sr).to(dev)
                noisy_spec = compute_disc_features(nsy_td, cln_td, source_sr=_p.sr).to(dev)

                # Unfreeze disc, train, re-freeze
                _disc.train()
                for param in _disc.parameters():
                    param.requires_grad = True

                # Sub-batch disc forward/backward to avoid OOM on large models (e.g. D4/KAN)
                _disc_sub_bs = disc_training.get("disc_sub_batch_size", 0)
                B = clean_spec.shape[0]
                if _disc_sub_bs > 0 and _disc_sub_bs < B:
                    # Accumulate gradients over sub-batches
                    _disc_opt.zero_grad()
                    _d_loss_accum = 0.0
                    _pred_enh_parts = []
                    for _sb_start in range(0, B, _disc_sub_bs):
                        _sb_end = min(_sb_start + _disc_sub_bs, B)
                        _sb_clean = _disc(clean_spec[_sb_start:_sb_end])
                        _sb_enh = _disc(enh_spec[_sb_start:_sb_end])
                        _sb_noisy = _disc(noisy_spec[_sb_start:_sb_end])
                        _sb_ones = torch.ones(_sb_end - _sb_start, 1, device=dev)
                        _sb_loss = (F.mse_loss(_sb_clean, _sb_ones)
                                    + F.mse_loss(_sb_enh.squeeze(), pesq_enh[_sb_start:_sb_end])
                                    + F.mse_loss(_sb_noisy.squeeze(), pesq_noisy[_sb_start:_sb_end]))
                        # Scale loss by sub-batch fraction for correct gradient magnitude
                        (_sb_loss * (_sb_end - _sb_start) / B).backward()
                        _d_loss_accum += _sb_loss.item() * (_sb_end - _sb_start) / B
                        _pred_enh_parts.append(_sb_enh.detach().cpu().squeeze())
                    clip_grad_norm_(_disc.parameters(), 1.0)
                    _disc_opt.step()
                    disc_losses_epoch.append(_d_loss_accum)
                    disc_pred_scores.append(torch.cat(_pred_enh_parts))
                    disc_true_scores.append(pesq_enh.detach().cpu())
                else:
                    one_labels = torch.ones(B, 1, device=dev)
                    pred_clean = _disc(clean_spec)
                    pred_enh = _disc(enh_spec)
                    pred_noisy = _disc(noisy_spec)
                    d_loss = (F.mse_loss(pred_clean, one_labels)
                              + F.mse_loss(pred_enh.squeeze(), pesq_enh)
                              + F.mse_loss(pred_noisy.squeeze(), pesq_noisy))
                    _disc_opt.zero_grad()
                    d_loss.backward()
                    clip_grad_norm_(_disc.parameters(), 1.0)
                    _disc_opt.step()
                    disc_losses_epoch.append(d_loss.item())
                    disc_pred_scores.append(pred_enh.detach().cpu().squeeze())
                    disc_true_scores.append(pesq_enh.detach().cpu())

                for param in _disc.parameters():
                    param.requires_grad = False
                _disc.eval()

                # Store for historical replay
                if _max_hist > 0:
                    for i in range(cln_td.shape[0]):
                        uid = f"epoch{epoch}_b{ind_batch}_i{i}"
                        _hist[uid] = {
                            "disc_input": enh_spec[i].detach().cpu(),
                            "score": pesq_enh[i].item(),
                        }
                        while len(_hist) > _max_hist:
                            _hist.popitem(last=False)

        # Mid-epoch checkpoint (training only, main process only)
        if midepoch_cp is not None and is_train and is_main_process():
            elapsed_min = (_time.monotonic() - _last_midepoch_save) / 60
            if elapsed_min >= checkpoint_interval_min:
                _last_midepoch_save = _time.monotonic()
                model_to_save_mid = model.module if is_distributed() else model
                torch.save(
                    {"epoch": epoch, "model": model_to_save_mid.state_dict(),
                     "optimizer": opt.state_dict()},
                    midepoch_cp + ".tmp",
                )
                os.replace(midepoch_cp + ".tmp", midepoch_cp)
                logger.info(
                    f"Mid-epoch checkpoint saved (epoch {epoch}, batch {ind_batch}/{max_steps})"
                )

        # Compute fast Zimtohrli metric during validation (no gradients)
        # Add to loss so validation loss is comparable to training loss
        if fast_val_metric is not None and not is_train:
            with torch.no_grad():
                # Convert spectrogram to time domain
                enhanced_td = istft(as_complex(enh))
                clean_td = istft(as_complex(clean))

                # Compute fast metric (parallelized, no autodiff overhead)
                fast_zimt_dist = fast_val_metric.compute_batch(enhanced_td, clean_td)
                fast_zimt_distances.append(fast_zimt_dist)
                # Add fast_zimt to total loss so validation matches training
                err = err + fast_zimt_dist

        l_mem.append(err.detach())

        # Update tqdm progress bar with current loss
        if len(l_mem) > 0:
            avg_loss = torch.stack(l_mem[-100:]).mean().item()
            pbar.set_postfix({"loss": f"{avg_loss:.4f}"}, refresh=False)

        # Collect audio samples for WandB logging (only during validation)
        if collect_audio_samples and len(audio_samples) < max_audio_samples and not is_train:
            try:
                # Convert spectrograms to time domain using istft
                clean_td = istft(as_complex(clean))
                noisy_td = istft(as_complex(noisy))
                enhanced_td = istft(as_complex(enh))
                audio_samples.append({
                    'clean': clean_td[0].detach().cpu(),
                    'noisy': noisy_td[0].detach().cpu(),
                    'enhanced': enhanced_td[0].detach().cpu(),
                })
            except Exception as e:
                logger.debug(f"Failed to collect audio sample for logging: {e}")

        # Profiling: mark end of compute, start of next dataloader wait
        _t_batch_start = _time.monotonic()
        _t_compute_total += _t_batch_start - _t_data_end
        _t_profile_batches += 1

        if ind_batch % log_freq == 0:
            l_mean = torch.stack(l_mem[-100:]).mean().cpu()
            if torch.isnan(l_mean):
                check_finite_module(model)
            l_dict = {"loss": l_mean.item()}
            if lr_scheduler_values is not None:
                l_dict["lr"] = opt.param_groups[0]["lr"]
            if wd_scheduler_values is not None:
                l_dict["wd"] = opt.param_groups[0]["weight_decay"]
            if log_timings:
                l_dict["t_sample"] = batch.timings[:-1].sum()
                l_dict["t_batch"] = batch.timings[-1].mean()  # last is for whole batch
            if _t_profile_batches > 0:
                avg_data = _t_data_total / _t_profile_batches
                avg_compute = _t_compute_total / _t_profile_batches
                l_dict["t_data"] = round(avg_data, 3)
                l_dict["t_compute"] = round(avg_compute, 3)
                l_dict["data_pct"] = round(100 * _t_data_total / (_t_data_total + _t_compute_total), 1)
            if debug or (not is_train and losses.store_component_losses):
                l_dict.update(
                    {
                        n: torch.mean(torch.stack(vals[-bs:])).item()
                        for n, vals in losses.get_summaries()
                    }
                )
            elif is_train and losses.store_component_losses:
                import builtins
                if getattr(builtins, "WANDB_ENABLED", False):
                    l_dict.update(
                        {
                            n: torch.mean(torch.stack(vals[-bs:])).item()
                            for n, vals in losses.get_summaries()
                            if len(vals) >= bs
                        }
                    )
            # Log fast zimtohrli metric during validation
            if fast_zimt_distances and not is_train:
                l_dict["fast_zimt"] = np.mean(fast_zimt_distances[-100:])
            step = str(ind_batch).rjust(len(str(max_steps)))
            log_metrics(f"[{epoch}] [{step}/{max_steps}]", l_dict)
            summary_write(
                clean.detach(),
                noisy.detach(),
                enh.detach(),
                batch.snr.detach(),
                lsnr.detach().float(),
                summary_dir,
                prefix=split,
            )
    pbar.close()
    try:
        cleanup(err, noisy, clean, enh, m, feat_erb, feat_spec, batch)
    except UnboundLocalError as err:
        logger.error(str(err))

    avg_loss = torch.stack(l_mem).mean().cpu().item()

    # Prepare return value
    result = {"loss": avg_loss}

    # Include fast zimtohrli metric if computed
    if fast_zimt_distances:
        result["fast_zimt"] = np.mean(fast_zimt_distances)

    # Include audio samples if collected
    if collect_audio_samples and len(audio_samples) > 0:
        result["audio_samples"] = audio_samples

    # Compute disc metrics if inline training happened
    if disc_losses_epoch:
        disc_avg_loss = np.mean(disc_losses_epoch)
        pesq_corr = 0.0
        if disc_pred_scores and disc_true_scores:
            pred_all = torch.cat(disc_pred_scores).numpy()
            true_all = torch.cat(disc_true_scores).numpy()
            if len(pred_all) > 1 and np.std(pred_all) > 0 and np.std(true_all) > 0:
                pesq_corr = float(np.corrcoef(pred_all, true_all)[0, 1])
        logger.info(f"[{epoch}] Discriminator inline: {len(disc_losses_epoch)} steps, avg loss: {disc_avg_loss:.4f}, PESQ corr: {pesq_corr:.4f}")
        result["disc_loss"] = disc_avg_loss
        result["disc_pesq_corr"] = pesq_corr

    # For backward compatibility, return just loss for training
    if is_train and "disc_loss" not in result:
        return avg_loss
    if is_train:
        return result

    # For validation/test, return dict with all metrics
    return result


def setup_losses() -> Loss:
    global state, istft
    assert state is not None

    p = ModelParams()

    istft = Istft(p.fft_size, p.hop_size, torch.as_tensor(state.fft_window().copy())).to(
        get_device()
    )
    loss = Loss(state, istft).to(get_device())
    # loss = torch.jit.script(loss)
    return loss


def load_opt(
    cp_dir: Optional[str], model: nn.Module, mask_only: bool = False, df_only: bool = False
) -> optim.Optimizer:
    lr = config("LR", 5e-4, float, section="optim")
    momentum = config("momentum", 0, float, section="optim")  # For sgd, rmsprop
    decay = config("weight_decay", 0.05, float, section="optim")
    optimizer = config("optimizer", "adamw", str, section="optim").lower()
    betas: Tuple[int, int] = config(
        "opt_betas", [0.9, 0.999], Csv(float), section="optim", save=False  # type: ignore
    )
    if mask_only:
        params = []
        for n, p in model.named_parameters():
            if not ("dfrnn" in n or "df_dec" in n):
                params.append(p)
    elif df_only:
        params = (p for n, p in model.named_parameters() if "df" in n.lower())
    else:
        params = model.parameters()
    supported = {
        "adam": lambda p: optim.Adam(p, lr=lr, weight_decay=decay, betas=betas, amsgrad=True),
        "adamw": lambda p: optim.AdamW(p, lr=lr, weight_decay=decay, betas=betas, amsgrad=True),
        "sgd": lambda p: optim.SGD(p, lr=lr, momentum=momentum, nesterov=True, weight_decay=decay),
        "rmsprop": lambda p: optim.RMSprop(p, lr=lr, momentum=momentum, weight_decay=decay),
    }
    if optimizer not in supported:
        raise ValueError(
            f"Unsupported optimizer: {optimizer}. Must be one of {list(supported.keys())}"
        )
    opt = supported[optimizer](params)
    logger.debug(f"Training with optimizer {opt}")
    if cp_dir is not None:
        try:
            read_cp(opt, "opt", cp_dir, log=False)
        except ValueError as e:
            logger.error(f"Could not load optimizer state: {e}")
    for group in opt.param_groups:
        group.setdefault("initial_lr", lr)
    return opt


def setup_lrs(steps_per_epoch: int) -> np.ndarray:
    lr = config.get("lr", float, "optim")
    num_epochs = config.get("max_epochs", int, "train")
    lr_min = config("lr_min", 1e-6, float, section="optim")
    lr_warmup = config("lr_warmup", 1e-4, float, section="optim")
    assert lr_warmup < lr
    warmup_epochs = config("warmup_epochs", 3, int, section="optim")
    lr_cycle_mul = config("lr_cycle_mul", 1.0, float, section="optim")
    lr_cycle_decay = config("lr_cycle_decay", 0.5, float, section="optim")
    lr_cycle_epochs = config("lr_cycle_epochs", -1, int, section="optim")
    lr_values = cosine_scheduler(
        lr,
        lr_min,
        epochs=num_epochs,
        niter_per_ep=steps_per_epoch,
        warmup_epochs=warmup_epochs,
        start_warmup_value=lr_warmup,
        initial_ep_per_cycle=lr_cycle_epochs,
        cycle_decay=lr_cycle_decay,
        cycle_mul=lr_cycle_mul,
    )
    return lr_values


def setup_wds(steps_per_epoch: int) -> Optional[np.ndarray]:
    decay = config("weight_decay", 0.05, float, section="optim")
    decay_end = config("weight_decay_end", -1, float, section="optim")
    if decay_end == -1:
        return None
    if decay == 0.0:
        decay = 1e-12
        logger.warning("Got 'weight_decay_end' value > 0, but weight_decay is disabled.")
        logger.warning(f"Setting initial weight decay to {decay}.")
        config.overwrite("optim", "weight_decay", decay)
    num_epochs = config.get("max_epochs", int, "train")
    decay_values = cosine_scheduler(
        decay, decay_end, niter_per_ep=steps_per_epoch, epochs=num_epochs
    )
    return decay_values


@torch.no_grad()
def summary_write(
    clean: Tensor,
    noisy: Tensor,
    enh: Tensor,
    snrs: Tensor,
    lsnr: Tensor,
    summary_dir: str,
    prefix="train",
    idx: Optional[int] = None,
):
    global state
    assert state is not None

    p = ModelParams()
    bs = snrs.shape[0]
    if idx is None:
        idx = random.randrange(bs)
    snr = snrs[idx].detach().cpu().item()

    def synthesis(x: Tensor) -> Tensor:
        return torch.as_tensor(state.synthesis(make_np(as_complex(x.detach()))))

    import soundfile as _sf

    def _save_wav(path: str, x: Tensor, sr: int):
        arr = x.squeeze().cpu().numpy()
        _sf.write(path, arr.T if arr.ndim == 2 else arr, sr)

    _save_wav(os.path.join(summary_dir, f"{prefix}_clean_snr{snr}.wav"), synthesis(clean[idx]), p.sr)
    _save_wav(os.path.join(summary_dir, f"{prefix}_noisy_snr{snr}.wav"), synthesis(noisy[idx]), p.sr)
    _save_wav(os.path.join(summary_dir, f"{prefix}_enh_snr{snr}.wav"), synthesis(enh[idx]), p.sr)
    np.savetxt(
        os.path.join(summary_dir, f"{prefix}_lsnr_snr{snr}.txt"),
        lsnr[idx].detach().cpu().numpy(),
        fmt="%.3f",
    )


def summary_noop(*__args, **__kwargs):  # type: ignore
    pass


def get_sigusr1_handler(base_dir):
    def h(*__args):  # type: ignore
        global should_stop
        logger.warning("Received timeout signal. Stopping after current epoch")
        should_stop = True
        continue_file = os.path.join(base_dir, "continue")
        logger.warning(f"Writing {continue_file}")
        open(continue_file, "w").close()

    return h


def get_sigterm_handler():
    def h(*__args):  # type: ignore
        global should_stop, spot_interrupted
        logger.warning("Received SIGTERM — spot instance interruption likely. Stopping after current epoch.")
        should_stop = True
        spot_interrupted = True

    return h


def cleanup(*args):
    import gc

    for arg in args:
        del arg
    gc.collect()
    torch.cuda.empty_cache()


def convert_model_to_data_parallel(model):
    """Convert a pytorch module to a data parallel module.

    Args:
        model (nn.model): pytorch model.


    Returns:
        model (nn.DataParallel): pytorch model for multi gpu.
    """
    model_dict = dict()
    pattern = re.compile("module.")
    for model_key, model_value in model.state_dict().items():
        if re.search("module", model_key):
            model_dict[re.sub(pattern, "", model_key)] = model_value
        else:
            model_dict = model.state_dict()
    model.load_state_dict(model_dict)
    model = nn.DataParallel(model)
    return model


if __name__ == "__main__":
    from icecream import ic, install

    ic.includeContext = True
    install()
    main()
