"""Zimtohrli perceptual loss - DeepFilterNet integration.

ZimtohrliLoss lives in the differentiable_zimtohrli package.
This module re-exports it and provides get_zimtohrli_loss_from_config
for DeepFilterNet's config system.
"""

from typing import Optional
from loguru import logger

try:
    from differentiable_zimtohrli import ZimtohrliLoss
    ZIMTOHRLI_AVAILABLE = True
except ImportError:
    ZIMTOHRLI_AVAILABLE = False
    ZimtohrliLoss = None
    logger.warning(
        "differentiable_zimtohrli not installed. ZimtohrliLoss will be disabled. "
        "Install with: pip install -e /path/to/differentiable-zimtohrli"
    )


def get_zimtohrli_loss_from_config(config_fn) -> Optional["ZimtohrliLoss"]:
    """Create ZimtohrliLoss from DeepFilterNet config file."""
    factor = config_fn("factor", 0.0, float, section="zimtohrliloss")

    if factor <= 0:
        return None

    if not ZIMTOHRLI_AVAILABLE:
        logger.warning(
            f"ZimtohrliLoss requested (factor={factor}) but differentiable_zimtohrli "
            "not installed. Skipping."
        )
        return None

    model_sr = config_fn("sr", 48000, int, section="df")
    alignment_mode = config_fn("alignment_mode", "diagonal", str, section="zimtohrliloss")
    device = config_fn("device", "cpu", str, section="zimtohrliloss")
    enzyme_workers = config_fn("enzyme_workers", 32, int, section="zimtohrliloss")
    use_enzyme = config_fn("use_enzyme_rotators", True, bool, section="zimtohrliloss")
    use_fir_rotators = config_fn("use_fir_rotators", False, bool, section="zimtohrliloss")
    fir_threshold_db = config_fn("fir_threshold_db", -80.0, float, section="zimtohrliloss")
    sub_batch_size = config_fn("sub_batch_size", 0, int, section="zimtohrliloss")
    use_freq_domain_rotators = config_fn("use_freq_domain_rotators", False, bool, section="zimtohrliloss")
    freq_domain_chunk_size = config_fn("freq_domain_chunk_size", 32, int, section="zimtohrliloss")
    use_gradient_checkpointing = config_fn("use_gradient_checkpointing", True, bool, section="zimtohrliloss")
    crop_len_s = config_fn("crop_len_s", 0.0, float, section="zimtohrliloss")

    return ZimtohrliLoss(
        model_sr=model_sr,
        factor=factor,
        alignment_mode=alignment_mode,
        device=device,
        use_enzyme_rotators=use_enzyme,
        enzyme_max_workers=enzyme_workers,
        use_fir_rotators=use_fir_rotators,
        fir_threshold_db=fir_threshold_db,
        use_freq_domain_rotators=use_freq_domain_rotators,
        freq_domain_chunk_size=freq_domain_chunk_size,
        sub_batch_size=sub_batch_size if sub_batch_size > 0 else None,
        crop_len_s=crop_len_s if crop_len_s > 0 else None,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
