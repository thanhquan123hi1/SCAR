"""Train M2-Plus (hierarchical YAML configuration & CLI)."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.config.config_utils import (
    coerce_config_to_parser_types,
    flatten_config,
    generate_run_dir,
    load_merged_config,
    resolve_training_list_dir,
)
from training.models import get_config, get_lightweight_config, model_architecture, model_from_config, validate_model_config
from training.loss.losses import BOUNDARY_DT_MODES, MOD_CONTRAST_MODES, SegmentationLoss
from training.dataset.benchmark_profiles import DATASET_IDS, MYOPSPP_DATASET
from training.run_layout import RunLayout, is_final_checkpoint
from training.trainer.trainer import Trainer, load_checkpoint, seed_everything


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="training/config/models/m2_plus.yaml",
        help="Path to YAML config (e.g. m2_plus.yaml or lightweight_m2_plus.yaml), or testing for small CPU checks",
    )
    parser.add_argument(
        "--base-config",
        default=str(PROJECT_ROOT / "training" / "config" / "base.yaml"),
        help="Path to base YAML config",
    )
    parser.add_argument(
        "--data-root",
        "--data_root",
        default="E:/STUDY/DATASET/MyoPS380/Processed_data",
    )
    parser.add_argument(
        "--list-dir",
        "--list_dir",
        default=str(PROJECT_ROOT / "preprocessing" / "splits" / "myops380_no_val"),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory; defaults to outputs/runs/{model_name}_seed{seed}_{YYYY-MM-DD_HHhMM}",
    )
    parser.add_argument(
        "--run-root",
        default=str(PROJECT_ROOT / "outputs" / "runs"),
        help="Root directory for automated timestamped runs",
    )
    parser.add_argument("--run-id", default=None, help="Named run directory under --run-root")
    parser.add_argument("--ce-weight", type=float, default=0.2)
    parser.add_argument("--pathology-reduction", choices=("positive", "sample"), default="positive",
                        help="Conditional AAR/scar mean: legacy positive slices, or all samples for stable accumulation")
    parser.add_argument("--dice-weight", type=float, default=0.8)
    parser.add_argument("--negative-slice-handling", choices=("none", "mask", "batch"), default="batch")
    parser.add_argument("--dice-normalization", choices=("weights", "classes"), default="classes",
                        help="Dice divisor: sum of selected weights, or number of classes as in I-MMSeg")
    parser.add_argument("--masked-negative-slices", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--batch-dice", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-background", action=argparse.BooleanOptionalAction, default=True,
                        help="Include background in Dice (I-MMSeg default: true)")
    parser.add_argument(
        "--aar-weight",
        type=float,
        default=0.0,
        help="Weight for conditional Area-at-Risk (AAR / Edema-Inclusive) auxiliary Dice loss (default: 0.0)",
    )
    parser.add_argument(
        "--scar-weight",
        type=float,
        default=0.0,
        help="Weight for conditional Scar auxiliary Dice loss (default: 0.0)",
    )
    parser.add_argument(
        "--anat-contrast-weight",
        type=float,
        default=0.0,
        help="Weight for anatomical ring-consistent and FP-suppressing pathology loss (default: 0.0)",
    )
    parser.add_argument("--hier-dice-weight", type=float, default=0.0,
                        help="Weight for clean hierarchical batch Dice over {MyoRing, AAR, Scar} (default: 0.0)")
    parser.add_argument("--slice-hier-weight", type=float, default=0.0,
                        help="Weight for per-slice positive-masked hierarchical Tversky/Dice over {MyoRing, AAR, Scar} (default: 0.0)")
    parser.add_argument("--hier-region-weights", nargs="+", type=float, default=None,
                        help="Optional 3 weights [ring, aar, scar] for hier_dice_loss")
    parser.add_argument("--ring-tversky-beta", type=float, default=0.5,
                        help="Tversky FN weight beta for MyoRing in hier_dice_loss (0.5 = standard Dice)")
    parser.add_argument("--aar-tversky-beta", type=float, default=0.5,
                        help="Tversky FN weight beta for AAR/EdemaIncl in hier_dice_loss (0.5 = standard Dice)")
    parser.add_argument("--boundary-dt-weight", type=float, default=0.0,
                        help="Weight for distance-transform Hausdorff surrogate loss over {MyoRing, AAR, Scar} (default: 0.0)")
    parser.add_argument("--boundary-dt-slice-weight", type=float, default=0.0,
                        help="Blend fraction [0, 1] for per-slice normalized Karimi HD-DT (default: 0.0)")
    parser.add_argument("--boundary-dt-mode", choices=BOUNDARY_DT_MODES, default="sym_bce",
                        help="Distance-transform HD loss mode (default: sym_bce)")
    parser.add_argument("--boundary-dt-power", type=float, default=2.0)
    parser.add_argument("--boundary-dt-scale", type=float, default=16.0)
    parser.add_argument("--boundary-dt-scales", nargs="+", type=float, default=None,
                        help="Optional 3 per-region distance scales [ring, aar, scar] for boundary_dt_loss")
    parser.add_argument("--boundary-dt-region-weights", nargs="+", type=float, default=None,
                        help="Optional 3 region weights [ring, aar, scar] for boundary_dt_loss")
    parser.add_argument("--boundary-dt-max-steps", type=int, default=32)
    parser.add_argument("--boundary-dt-empty-val", type=float, default=1.0)
    parser.add_argument("--boundary-dt-empty-vals", nargs="+", type=float, default=None,
                        help="Optional 3 per-region empty-slice penalties [ring, aar, scar] for boundary_dt_loss")
    parser.add_argument("--boundary-dt-margin", type=float, default=0.0)
    parser.add_argument("--boundary-dt-max-norm", type=float, default=None)
    parser.add_argument("--boundary-dt-myo-fp-alpha", type=float, default=0.0)
    parser.add_argument("--norm-myo-dt-weight", type=float, default=0.0)
    parser.add_argument("--intra-myo-far-fp-weight", type=float, default=0.0)
    parser.add_argument("--empty-slice-fp-weight", type=float, default=0.0)
    parser.add_argument("--mod-aux-weight", type=float, default=0.0)
    parser.add_argument("--mod-contrast-weight", type=float, default=0.0)
    parser.add_argument("--mod-contrast-mode", choices=MOD_CONTRAST_MODES, default="legacy_supcon")
    parser.add_argument(
        "--dice-class-weights",
        nargs="+",
        type=float,
        default=[0.5, 1.0, 1.0, 1.0],
        help="Class weights for Dice loss; I-MMSeg halves background weight",
    )
    parser.add_argument(
        "--ce-class-weights",
        nargs="+",
        type=float,
        default=None,
        help="Class weights for Cross-Entropy loss, e.g. 0.2 1.0 2.0 2.0 (default: equal weights)",
    )
    parser.add_argument("--sampler", choices=("none", "rare"), default="none")
    parser.add_argument("--rare-boost", type=float, default=2.0)
    parser.add_argument("--foreground-boost", type=float, default=1.3)
    parser.add_argument("--ablation", type=str.upper, choices=["M2-PLUS", "LIGHTWEIGHT_M2_PLUS"], default="M2-PLUS")
    parser.add_argument("--epochs", "--max_epochs", dest="max_epochs", type=int, default=300)
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=16,
        help="microbatch on one device",
    )
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--lr", "--base_lr", dest="base_lr", type=float, default=0.0003333)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--img-size", "--img_size", dest="img_size", type=int, default=128)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--amp", choices=["auto", "none", "fp16", "bf16"], default="auto")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="recompute encoder blocks to reduce activation memory",
    )
    parser.add_argument("--clip-grad", type=float, default=0.0)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=4)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    validation = parser.add_mutually_exclusive_group()
    validation.add_argument("--no-val", "--no_val", action="store_true", default=True,
                            help="MyoPS380 default: fixed 304 train / 76 test, final model/seed checkpoint only")
    validation.add_argument("--with-val", dest="no_val", action="store_false", default=argparse.SUPPRESS,
                            help="Opt into validation; supply a train/val/test --list-dir")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="held-out TRAIN patients if val.txt is absent",
    )
    parser.add_argument("--label-order", choices=["legacy", "canonical"], default="legacy")
    parser.add_argument("--dataset", dest="dataset_id", choices=DATASET_IDS, default="myops380",
                        help="Named benchmark; MyoPS++ selects separate cache/lists/output defaults")
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="0 disables early stopping; measured in validation epochs",
    )
    parser.add_argument("--min-delta", type=float, default=0.0, help="minimum Dice gain to reset patience")
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        choices=[0],
        help="compatibility option; only 0 is supported (save final checkpoint, plus best.pt with validation)",
    )
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--resume",
        default=None,
        help="complete state from this pipeline; keep original training settings",
    )
    parser.add_argument("--pretrained", default=None, help="explicit R50-ViT-B_16.npz encoder initialization")
    parser.add_argument("--init-weights", default=None, help="checkpoint path to initialize full model weights before training")
    parser.add_argument(
        "--epochs-per-run",
        type=int,
        default=0,
        help="pause after N additional epochs while preserving the planned LR schedule",
    )
    return parser


def parse_args(argv=None):
    """Resolve base YAML < model YAML < explicit CLI, without starting training."""
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default="training/config/models/m2_plus.yaml")
    pre_parser.add_argument("--base-config", default=str(PROJECT_ROOT / "training/config/base.yaml"))
    pre_parser.add_argument("--dataset", dest="dataset_id", choices=DATASET_IDS, default=None)
    # Track explicit CLI initialization separately from YAML defaults. A resume
    # restores initialized weights/state from the checkpoint, not the source file.
    pre_parser.add_argument("--pretrained", default=None)
    pre_parser.add_argument("--init-weights", default=None)
    pre_args, _ = pre_parser.parse_known_args(argv)
    config_name = pre_args.config
    if config_name == "testing":
        config_name = "testing.yaml"
    config_path = Path(config_name)
    if not config_path.is_absolute() and (PROJECT_ROOT / config_path).is_file():
        config_path = PROJECT_ROOT / config_path
    merged = load_merged_config(config_path, pre_args.base_config, dataset_id=pre_args.dataset_id)
    parser = build_parser()
    parser.set_defaults(**coerce_config_to_parser_types(flatten_config(merged), parser))
    args = parser.parse_args(argv)
    args.list_dir = resolve_training_list_dir(args.list_dir, args.dataset_id, args.no_val)
    if args.resume:
        if pre_args.pretrained is not None or pre_args.init_weights is not None:
            parser.error("--resume, --pretrained and --init-weights are mutually exclusive on the CLI")
        args.pretrained = args.init_weights = None
    if args.no_val and (args.patience != 0 or args.min_delta != 0):
        parser.error("--no-val requires patience=0 and min_delta=0")
    if args.dataset_id == MYOPSPP_DATASET and (not args.no_val or args.label_order != "canonical"):
        parser.error("MyoPS++ predicted ROI requires --no-val and canonical labels")
    if args.save_every != 0:
        parser.error("save_every must be 0: save final checkpoint, plus best.pt with validation")
    for key in ("max_epochs", "batch_size", "accum_steps", "img_size", "cpu_threads", "log_every"):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if args.img_size < 32 or args.img_size % 16:
        parser.error("img_size must be a multiple of 16 and >=32")
    if args.base_lr <= 0 or args.weight_decay < 0 or (not args.no_val and not 0 < args.val_fraction < 1):
        parser.error("Require lr>0, weight_decay>=0, 0<val_fraction<1")
    for key in ("base_lr", "weight_decay", "val_fraction", "min_delta", "clip_grad", "ce_weight", "dice_weight", "aar_weight", "scar_weight", "anat_contrast_weight", "hier_dice_weight", "ring_tversky_beta", "aar_tversky_beta", "boundary_dt_weight", "boundary_dt_power", "boundary_dt_scale", "boundary_dt_empty_val", "boundary_dt_margin", "boundary_dt_myo_fp_alpha", "norm_myo_dt_weight", "intra_myo_far_fp_weight", "empty_slice_fp_weight", "mod_aux_weight", "mod_contrast_weight"):
        if not math.isfinite(getattr(args, key)):
            parser.error(f"{key} must be finite")
    for key in ("num_workers", "patience", "min_delta", "save_every", "epochs_per_run", "clip_grad", "ce_weight", "dice_weight", "aar_weight", "scar_weight", "anat_contrast_weight", "hier_dice_weight", "boundary_dt_weight", "boundary_dt_empty_val", "boundary_dt_margin", "boundary_dt_myo_fp_alpha", "norm_myo_dt_weight", "intra_myo_far_fp_weight", "empty_slice_fp_weight", "mod_aux_weight", "mod_contrast_weight"):
        if getattr(args, key) < 0:
            parser.error(f"{key} must be nonnegative")
    if args.boundary_dt_power <= 0 or args.boundary_dt_scale <= 0 or args.boundary_dt_max_steps < 1:
        parser.error("boundary_dt_power, boundary_dt_scale, and boundary_dt_max_steps must be positive")
    if not 0.0 < args.ring_tversky_beta < 1.0 or not 0.0 < args.aar_tversky_beta < 1.0:
        parser.error("ring_tversky_beta and aar_tversky_beta must be strictly between 0 and 1")
    if args.ce_weight + args.dice_weight <= 0:
        parser.error("At least one loss weight must be positive")
    for key in ("dice_class_weights", "ce_class_weights"):
        weights = getattr(args, key)
        if weights is not None and (len(weights) != 4 or any(not math.isfinite(v) or v < 0 for v in weights)
                                    or not math.isfinite(sum(weights)) or sum(weights) <= 0):
            parser.error(f"{key} requires four finite nonnegative weights with positive sum")
    if any(not math.isfinite(v) or v <= 0 for v in (args.rare_boost, args.foreground_boost)):
        parser.error("Sampler weights must be finite and positive")
    if sum(bool(v) for v in (args.resume, args.pretrained, args.init_weights)) > 1:
        parser.error("--resume, --pretrained and --init-weights are mutually exclusive")
    if args.run_id and (args.run_id in {".", ".."} or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in args.run_id)):
        parser.error("run-id may contain only letters, digits, dots, underscores, and hyphens")
    if args.run_id and args.output_dir not in (None, "auto"):
        parser.error("Use either --run-id or --output-dir")
    if merged["model"].get("num_classes", 4) != 4:
        parser.error("This data contract requires four canonical classes")
    selected = dict(merged["model"]) | {"ablation": args.ablation}
    validate_model_config(selected)
    # Validate the YAML identity too, so CLI cannot hide a retired architecture.
    validate_model_config(merged["model"])
    try:
        SegmentationLoss(
            ce_weight=args.ce_weight, dice_weight=args.dice_weight,
            aar_weight=args.aar_weight, scar_weight=args.scar_weight,
            anat_contrast_weight=args.anat_contrast_weight,
            hier_dice_weight=args.hier_dice_weight,
            slice_hier_weight=args.slice_hier_weight,
            hier_region_weights=args.hier_region_weights,
            ring_tversky_beta=args.ring_tversky_beta,
            aar_tversky_beta=args.aar_tversky_beta,
            boundary_dt_weight=args.boundary_dt_weight,
            boundary_dt_slice_weight=args.boundary_dt_slice_weight,
            boundary_dt_mode=args.boundary_dt_mode,
            boundary_dt_power=args.boundary_dt_power,
            boundary_dt_scale=args.boundary_dt_scale,
            boundary_dt_scales=args.boundary_dt_scales,
            boundary_dt_region_weights=args.boundary_dt_region_weights,
            boundary_dt_max_steps=args.boundary_dt_max_steps,
            boundary_dt_empty_val=args.boundary_dt_empty_val,
            boundary_dt_empty_vals=args.boundary_dt_empty_vals,
            boundary_dt_margin=args.boundary_dt_margin,
            boundary_dt_max_norm=args.boundary_dt_max_norm,
            boundary_dt_myo_fp_alpha=args.boundary_dt_myo_fp_alpha,
            norm_myo_dt_weight=args.norm_myo_dt_weight,
            intra_myo_far_fp_weight=args.intra_myo_far_fp_weight,
            empty_slice_fp_weight=args.empty_slice_fp_weight,
            mod_aux_weight=args.mod_aux_weight,
            mod_contrast_weight=args.mod_contrast_weight,
            mod_contrast_mode=args.mod_contrast_mode,
            pathology_reduction=args.pathology_reduction,
            negative_slice_handling=args.negative_slice_handling,
            masked_negative_slices=args.masked_negative_slices,
            batch_dice=args.batch_dice, include_background=args.include_background,
            dice_normalization=args.dice_normalization,
        ).validate_accumulation(args.accum_steps)
    except ValueError as exc:
        parser.error(str(exc))
    return args, merged


def _load_initial_weights(model, path):
    """Warm-start a compatible SCAR checkpoint with canonical output semantics."""
    checkpoint = load_checkpoint(path)
    # Matching M2-Plus checkpoints must load every parameter. Partial loading
    # could silently produce an untrained fusion block or classifier.
    model.load_state_dict(checkpoint["model"], strict=True)
    print(f"Initialized M2-Plus from {path}: all {len(model.state_dict())} tensors loaded")
    return [], []


def model_config_from_args(args, merged):
    """Resolve architecture identically for training and synthetic benchmarks."""
    section = merged["model"]
    selected = dict(section) | {"ablation": args.ablation}
    config = get_lightweight_config() if model_architecture(selected) == "lightweight_m2_plus" else get_config()
    if "resnet" in section:
        config.resnet.num_layers = tuple(section["resnet"]["num_layers"])
        config.resnet.width_factor = float(section["resnet"]["width_factor"])
    if "transformer" in section:
        config.transformer.dropout_rate = float(section["transformer"].get("dropout_rate", 0.1))
    for key in ("decoder_channels", "skip_channels", "fused_channels", "n_skip", "cross_attention_heads", "classifier", "activation", "sspanet_gate",
                "latent_dim", "fusion_version", "use_pos_enc", "sspanet_reduction",
                "use_skip_gates", "use_film", "use_cross_attention",
                "encoder_mode", "decoder_mode",
                "bottleneck_fusion", "skip_fusion", "decoder_refinement",
                "head_mode", "use_modality_aux", "use_modality_contrast"):
        if key in section:
            config[key] = tuple(section[key]) if key == "decoder_channels" else section[key]
    config.ablation = args.ablation
    config.gradient_checkpointing = args.gradient_checkpointing
    config.n_classes = 4
    if "architecture" in section:
        config.architecture = section["architecture"]
    if "model_name" in section:
        config.model_name = section["model_name"]
    return config


def main(argv=None):
    args, merged = parse_args(argv)
    for key in ("data_root", "list_dir"):
        path = Path(getattr(args, key)).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"{key} directory does not exist: {path}")
        setattr(args, key, str(path))
    if args.output_dir in (None, "auto"):
        if args.run_id:
            output = Path(args.run_root) / args.run_id
        elif args.resume:
            output = RunLayout.from_checkpoint(args.resume).root
        else:
            output = generate_run_dir(
                args.run_root,
                merged["model"].get("model_name", "M2-Plus"),
                seed=args.seed,
            )
    else:
        output = Path(args.output_dir)
    output = output.resolve()
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("Run directory is not empty; choose a new run-id or use --resume")
    if args.resume:
        if (RunLayout.from_checkpoint(args.resume).root != output or not is_final_checkpoint(
                args.resume, merged["model"].get("model_name", "M2-Plus"), args.seed)):
            raise ValueError("Resume from the final model/seed checkpoint into its original run directory")
    args.output_dir = str(output)
    args.model_name = merged["model"].get("model_name", "M2-Plus")
    config = model_config_from_args(args, merged)
    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed, args.deterministic)
    model = model_from_config(config, img_size=args.img_size, num_classes=4, ablation=args.ablation)
    if args.pretrained:
        model.load_pretrained_encoders(args.pretrained)
    elif getattr(args, "init_weights", None):
        _load_initial_weights(model, args.init_weights)
    return Trainer(model, args, output).fit()


if __name__ == "__main__":
    main()
