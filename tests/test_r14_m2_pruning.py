"""Tests for R14_M2_DynHead_ModAux_L5 step-down pruning variants (P1 & P2) and backward compatibility."""
from __future__ import annotations

from pathlib import Path
import pytest
import torch

from training.config.config_utils import load_merged_config
from training.loss.losses import SegmentationLoss
from training.models import model_from_config, validate_model_config
from training.trainer.trainer import _resume_model_config, load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _small_variant(yaml_name: str) -> dict:
    merged = load_merged_config(PROJECT_ROOT / "training/config/models" / yaml_name, dataset_id="myopspp_unet2d_roi128_1mm")
    mcfg = dict(merged["model"])
    mcfg["resnet"] = {"num_layers": [1, 1, 1], "width_factor": 0.5}
    mcfg["decoder_channels"] = [64, 32, 16, 16]
    mcfg["skip_channels"] = [256, 128, 32, 0]
    mcfg["fused_channels"] = 256
    mcfg["latent_dim"] = 128
    return merged, mcfg


def test_r14_m2_original_config_and_checkpoint_strict_preservation():
    """Ensure R14_M2_DynHead_ModAux_L5 original config and saved .pt checkpoint remain 100% intact."""
    orig_merged, orig_small = _small_variant("lightweight_e5_b1r_s3_l5_dynhead_modaux.yaml")
    validate_model_config(orig_small)
    resumed = _resume_model_config(orig_small)
    assert resumed["use_modality_contrast"] is True
    assert resumed["head_mode"] == "dynamic_cond"

    model = model_from_config(orig_small, img_size=64, num_classes=4)
    assert model.mod_aux is not None and model.mod_aux.embed_cine is not None
    assert model.mod_aux.class_protos is not None

    saved_ckpt = PROJECT_ROOT / "outputs/myopspp_unet2d_roi128_1mm/runs/R14_M2_DynHead_ModAux_L5_seed1024/checkpoints/lightweighte5b1rs3l5dynheadmodaux_seed1024.pt"
    if saved_ckpt.is_file():
        ckpt = load_checkpoint(saved_ckpt)
        # Saved checkpoint predates use_modality_contrast key; must still load with strict=True!
        assert "use_modality_contrast" not in ckpt["model_config"]
        full_model = model_from_config(ckpt["model_config"], img_size=128, num_classes=4)
        full_model.load_state_dict(ckpt["model"], strict=True)
        full_model.eval()
        x = torch.zeros(1, 1, 128, 128)
        with torch.no_grad():
            out = full_model(x, x, x)
        assert out.shape == (1, 4, 128, 128) and torch.isfinite(out).all()


def test_r14_m2_p1_and_p2_forward_backward_and_pruned_params():
    """Verify P1 drops SupCon projections and P2 drops both SupCon and DynamicController cleanly."""
    p1_merged, p1_small = _small_variant("lightweight_r14_m2_p1_no_supcon.yaml")
    p2_merged, p2_small = _small_variant("lightweight_r14_m2_p2_edge_modaux.yaml")
    base_merged, base_small = _small_variant("lightweight_e5_b1r_s3_l5_calib_tversky.yaml")

    m_base = model_from_config(base_small, img_size=64, num_classes=4)
    m_p1 = model_from_config(p1_small, img_size=64, num_classes=4)
    m_p2 = model_from_config(p2_small, img_size=64, num_classes=4)

    # Verify parameter pruning
    assert m_p1.mod_aux is not None and m_p1.mod_aux.embed_cine is None and m_p1.mod_aux.class_protos is None
    assert m_p2.mod_aux is not None and m_p2.mod_aux.embed_cine is None and m_p2.mod_aux.class_protos is None
    assert not hasattr(m_p2.dynamic_head, "controller_l1")
    assert hasattr(m_p2.dynamic_head, "edge_refine")
    assert sum(p.numel() for p in m_p2.parameters()) < sum(p.numel() for p in m_p1.parameters())

    # Step-0 exact eval equivalence when sharing identical seed
    torch.manual_seed(777)
    m_base_eq = model_from_config(base_small, img_size=64, num_classes=4).eval()
    torch.manual_seed(777)
    m_p2_eq = model_from_config(p2_small, img_size=64, num_classes=4).eval()
    c = torch.randn(2, 1, 64, 64)
    p = torch.randn(2, 1, 64, 64)
    t = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        diff = (m_base_eq(c, p, t) - m_p2_eq(c, p, t)).abs().max().item()
    assert diff == 0.0

    # Train forward + backward with SegmentationLoss
    target = torch.randint(0, 4, (2, 64, 64))
    for merged, model in ((p1_merged, m_p1), (p2_merged, m_p2)):
        lcfg = merged["loss"]
        criterion = SegmentationLoss(
            ce_weight=lcfg["ce_weight"],
            dice_weight=lcfg["dice_weight"],
            ce_class_weights=lcfg["ce_class_weights"],
            dice_class_weights=lcfg["dice_class_weights"],
            hier_dice_weight=lcfg["hier_dice_weight"],
            ring_tversky_beta=lcfg["ring_tversky_beta"],
            aar_tversky_beta=lcfg["aar_tversky_beta"],
            boundary_dt_weight=lcfg["boundary_dt_weight"],
            boundary_dt_mode=lcfg["boundary_dt_mode"],
            boundary_dt_power=lcfg["boundary_dt_power"],
            boundary_dt_scale=lcfg["boundary_dt_scale"],
            boundary_dt_max_steps=lcfg["boundary_dt_max_steps"],
            boundary_dt_empty_val=lcfg["boundary_dt_empty_val"],
            mod_aux_weight=lcfg["mod_aux_weight"],
            mod_contrast_weight=lcfg["mod_contrast_weight"],
            negative_slice_handling="batch",
            dice_normalization="classes",
        )
        model.train()
        out = model(c, p, t)
        assert isinstance(out, dict) and "emb_cine" not in out["mod_aux"]
        losses = criterion(out, target)
        assert torch.isfinite(losses["loss"])
        losses["loss"].backward()
        assert model.dynamic_head.edge_gamma.grad is not None
