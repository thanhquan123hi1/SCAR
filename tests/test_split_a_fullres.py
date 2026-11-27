"""Unit tests for Step 3 Direction A (SplitA-FullRes-M2Plus) and backward compatibility."""
from __future__ import annotations

from pathlib import Path
import pytest
import torch

from training.config.config_utils import load_merged_config
from training.loss.losses import SegmentationLoss
from training.models import checkpoint_model_config, model_from_config, validate_model_config
from training.train import model_config_from_args, parse_args
from training.trainer.trainer import _configs_equal, _resume_model_config, load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _small_split_a_config() -> tuple[dict, dict]:
    merged = load_merged_config(
        PROJECT_ROOT / "training/config/models/split_a_fullres_m2_plus.yaml",
        dataset_id="myopspp_unet2d_roi128_1mm",
    )
    mcfg = dict(merged["model"])
    mcfg["resnet"] = {"num_layers": [1, 1, 1], "width_factor": 0.5}
    mcfg["decoder_channels"] = [64, 32, 16, 16]
    mcfg["fused_channels"] = 256
    mcfg["latent_dim"] = 128
    return merged, mcfg


def test_split_a_cli_parsing_and_model_config_wiring():
    """Ensure train.py CLI & YAML parser wire all Step 3 keys cleanly."""
    args, merged = parse_args([
        "--config", "training/config/models/split_a_fullres_m2_plus.yaml",
        "--dataset", "myopspp_unet2d_roi128_1mm",
    ])
    assert args.mod_contrast_mode == "proto_phys_v2"
    assert args.boundary_dt_max_steps == 48
    assert args.boundary_dt_scales == [12.0, 14.5, 16.0]

    cfg = model_config_from_args(args, merged)
    assert cfg.encoder_mode == "split_early"
    assert cfg.decoder_mode == "full_res_residual"
    assert cfg.head_mode == "wall_dynamic_cond"
    assert cfg.bottleneck_fusion == "multiscale_contrast"
    assert cfg.skip_fusion == "norm_contrast_anat_mean"
    assert cfg.decoder_channels == (256, 128, 64, 64)
    assert cfg.use_modality_aux is True
    assert cfg.use_modality_contrast is True


def test_split_a_forward_backward_zero_cpu_sync_and_branch_specialization(monkeypatch):
    """Verify SplitA forward/backward, independent modality branch gradients, and zero nonzero() syncs."""
    merged, mcfg = _small_split_a_config()
    validate_model_config(mcfg)
    model = model_from_config(mcfg, img_size=64, num_classes=4)

    # 4 skip fusions (including full-res skip3) and active prior guidance
    assert len(model.skip_fusions) == 4
    assert model.gate_skip3 is not None
    assert model.dec4.proj_skip is not None

    torch.manual_seed(42)
    cine = torch.randn(3, 1, 64, 64)
    psir = torch.randn(3, 1, 64, 64) * 1.5 + 0.3
    t2w = torch.randn(3, 1, 64, 64) * 0.8 - 0.2
    # Include empty-scar slice (slice 0 has only 0 and 1) to test class-absence edge cases
    target = torch.zeros(3, 64, 64, dtype=torch.long)
    target[0, 16:48, 16:48] = 1
    target[1, 12:50, 12:50] = 1
    target[1, 20:36, 20:36] = 2
    target[2, 14:48, 14:48] = 1
    target[2, 20:40, 20:40] = 2
    target[2, 24:34, 24:34] = 3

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
        boundary_dt_scales=lcfg["boundary_dt_scales"],
        boundary_dt_max_steps=lcfg["boundary_dt_max_steps"],
        boundary_dt_empty_val=lcfg["boundary_dt_empty_val"],
        mod_aux_weight=lcfg["mod_aux_weight"],
        mod_contrast_weight=lcfg["mod_contrast_weight"],
        mod_contrast_mode=lcfg["mod_contrast_mode"],
        negative_slice_handling="batch",
        dice_normalization="classes",
    )

    def _forbid_nonzero(*_args, **_kwargs):
        raise RuntimeError("torch.nonzero CPU-GPU sync is forbidden in proto_phys_v2!")

    monkeypatch.setattr(torch, "nonzero", _forbid_nonzero)
    monkeypatch.setattr(torch.Tensor, "nonzero", _forbid_nonzero)

    model.train()
    out = model(cine, psir, t2w)
    assert isinstance(out, dict) and out["logits"].shape == (3, 4, 64, 64)
    assert "emb_fused" in out["mod_aux"] and "protos_fused" in out["mod_aux"]

    losses = criterion(out, target)
    assert all(torch.isfinite(v) for v in losses.values())
    assert losses["mod_contrast_loss"].item() > 0.0
    losses["loss"].backward()

    # Early branches must receive distinct gradients for CINE vs PSIR vs T2w
    g_cine = model.encoder.early_cine["block1"].unit1.conv2.weight.grad
    g_psir = model.encoder.early_psir["block1"].unit1.conv2.weight.grad
    g_t2w = model.encoder.early_t2w["block1"].unit1.conv2.weight.grad
    assert g_cine is not None and g_psir is not None and g_t2w is not None
    assert not torch.allclose(g_cine, g_psir)
    assert not torch.allclose(g_psir, g_t2w)
    assert model.encoder.stem128_psir.conv1.weight.grad is not None
    assert model.mod_aux.prior_gamma.grad is not None
    assert model.mod_aux.protos_fused.grad is not None
    assert model.dynamic_head.controller_l2.weight.grad is not None

    # Eval mode returns pure tensor logits while keeping ModalityPriorAuxHeads active
    model.eval()
    with torch.no_grad():
        eval_logits = model(cine, psir, t2w)
    assert isinstance(eval_logits, torch.Tensor)
    assert eval_logits.shape == (3, 4, 64, 64) and torch.isfinite(eval_logits).all()


def test_split_a_pretrained_npz_loading_and_checkpoint_compatibility():
    """Verify real R50-ViT-B_16.npz loads into all 3 SplitA branches and legacy checkpoints stay intact."""
    npz_path = PROJECT_ROOT / "training/pretrained/R50-ViT-B_16.npz"
    if npz_path.is_file():
        merged = load_merged_config(
            PROJECT_ROOT / "training/config/models/split_a_fullres_m2_plus.yaml",
            dataset_id="myopspp_unet2d_roi128_1mm",
        )
        full_model = model_from_config(merged["model"], img_size=128, num_classes=4)
        full_model.load_pretrained_encoders(npz_path)

        w_c = full_model.encoder.early_cine["block2"].unit1.conv2.weight
        w_p = full_model.encoder.early_psir["block2"].unit1.conv2.weight
        w_t = full_model.encoder.early_t2w["block2"].unit1.conv2.weight
        assert torch.equal(w_c, w_p) and torch.equal(w_p, w_t)
        assert torch.equal(full_model.encoder.stem_cine.conv.weight, full_model.encoder.stem_psir.conv.weight)

        # Round-trip strict state_dict & resume metadata check
        sd = full_model.state_dict()
        recovered_cfg = checkpoint_model_config(full_model.config.to_dict(), sd)
        assert _configs_equal(_resume_model_config(recovered_cfg), _resume_model_config(full_model.config.to_dict()))
        reloaded = model_from_config(recovered_cfg, img_size=128, num_classes=4)
        reloaded.load_state_dict(sd, strict=True)

    # Verify saved legacy R14_M2 checkpoint still passes strict=True
    r14_ckpt = PROJECT_ROOT / "outputs/myopspp_unet2d_roi128_1mm/runs/R14_M2_DynHead_ModAux_L5_seed1024/checkpoints/lightweighte5b1rs3l5dynheadmodaux_seed1024.pt"
    if r14_ckpt.is_file():
        ckpt = load_checkpoint(r14_ckpt)
        m_r14 = model_from_config(ckpt["model_config"], img_size=128, num_classes=4)
        m_r14.load_state_dict(ckpt["model"], strict=True)
