import argparse
import csv
import os
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from config import get_paths, set_seed
from data.dataset import find_nii_adaptive, get_datasets
from models.student import LATUPStudent
from models.teacher import get_teacher_model, load_teacher_weights
from utils.loss_metrics import calculate_dice, calculate_hd95_per_channel


def inspect_metadata(case_dirs, sample_limit=10):
    """Verify unique segmentation labels, shapes, and voxel spacings across sample cases."""
    labels_seen = set()
    spacings_seen = set()
    shapes_seen = set()
    subset = case_dirs if sample_limit is None else case_dirs[:sample_limit]
    for cdir in subset:
        seg_path = find_nii_adaptive(cdir, "seg")
        if seg_path:
            nii = nib.load(seg_path)
            shapes_seen.add(tuple(int(s) for s in nii.shape[:3]))
            spacings_seen.add(tuple(round(float(z), 3) for z in nii.header.get_zooms()[:3]))
            labels_seen.update(np.unique(nii.get_fdata().astype(np.int16)).tolist())
    return sorted(labels_seen), sorted(spacings_seen), sorted(shapes_seen)


def summarize_records(records):
    """Aggregate per-case metrics into mean/std/median/IQR dictionary"""
    if not records:
        return {}
    metric_keys = [k for k in records[0] if k not in ("model", "case_id")]
    summary = {"n": len(records)}
    for k in metric_keys:
        vals = np.array([r[k] for r in records], dtype=np.float64)
        q25, q50, q75 = np.nanpercentile(vals, [25, 50, 75])
        summary[k] = float(np.nanmean(vals))
        summary[f"{k}_std"] = float(np.nanstd(vals))
        summary[f"{k}_med"] = float(q50)
        summary[f"{k}_iqr"] = float(q75 - q25)
    return summary


@torch.no_grad()
def evaluate_model(model, eval_loader, device, roi_size=(128, 128, 128), compute_hd95=True, desc=None):
    model.eval()
    records = []
    iterator = tqdm(eval_loader, desc=desc) if desc else eval_loader

    for batch in iterator:
        # Dataset returns: [image, label, sdf, case_name] (SDF is unused during evaluation)
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        case_names = batch[3] if len(batch) > 3 else [f"case_{len(records) + i}" for i in range(images.shape[0])]

        # Forward pass
        outputs = model(images)
        # Handle deep supervision tuple output (use primary full-resolution logits)
        if isinstance(outputs, (list, tuple)):
            outputs = outputs[0]

        preds = (torch.sigmoid(outputs) > 0.5).float()

        # Calculate validation metrics per case across the dataset
        for b in range(images.shape[0]):
            p_b = preds[b:b + 1]
            l_b = labels[b:b + 1]
            # Per-channel Dice [WT, TC, ET]
            dices = calculate_dice(p_b, l_b)
            rec = {
                "case_id": case_names[b],
                "wt_dice": dices[0],
                "tc_dice": dices[1],
                "et_dice": dices[2],
                "avg_dice": float(np.mean(dices)),
            }
            if compute_hd95:
                # 95th percentile Hausdorff Distance (HD95) in voxels/mm
                hd95s = calculate_hd95_per_channel(p_b, l_b, roi_size=roi_size)
                rec.update({
                    "wt_hd95": hd95s[0],
                    "tc_hd95": hd95s[1],
                    "et_hd95": hd95s[2],
                    "avg_hd95": float(np.mean(hd95s)),
                })
            records.append(rec)

    return summarize_records(records), records


def print_summary(summaries_by_model, title):
    print(f"\n==================== {title} ====================")
    for model_name, s in summaries_by_model.items():
        if not s:
            continue

        def fmt_dsc(key):
            return (
                f"{s[key] * 100:.2f}±{s[f'{key}_std'] * 100:.2f}% "
                f"(med {s[f'{key}_med'] * 100:.2f}, IQR {s[f'{key}_iqr'] * 100:.2f})"
            )

        print(f"Model: {model_name} (N={s['n']})")
        print(f"  Avg DSC : {fmt_dsc('avg_dice')}")
        print(f"  WT  DSC : {fmt_dsc('wt_dice')}")
        print(f"  TC  DSC : {fmt_dsc('tc_dice')}")
        print(f"  ET  DSC : {fmt_dsc('et_dice')}")

        if "avg_hd95" in s:
            def fmt_hd(key):
                return f"{s[key]:.2f}±{s[f'{key}_std']:.2f} (med {s[f'{key}_med']:.2f}, IQR {s[f'{key}_iqr']:.2f})"

            print(f"  Avg HD95: {fmt_hd('avg_hd95')} mm")
            print(f"  WT  HD95: {fmt_hd('wt_hd95')} mm")
            print(f"  TC  HD95: {fmt_hd('tc_hd95')} mm")
            print(f"  ET  HD95: {fmt_hd('et_hd95')} mm")


# ============================================================
# 3. Efficiency Benchmarking Functions
# ============================================================
def benchmark_model(model, model_name, input_size=(1, 4, 128, 128, 128), device='cuda'):
    try:
        from thop import profile
    except ImportError:
        profile = None

    device = torch.device(device)
    model.to(device)
    model.eval()

    # Create dummy input
    dummy_input = torch.randn(input_size).to(device)

    # --- 1. Params & MACs ---
    params_m, macs_g, tflops = 0, 0, 0
    if profile is not None:
        try:
            # Wrapper to handle models that return tuples
            class Wrapper(nn.Module):
                def __init__(self, m): super().__init__(); self.m = m

                def forward(self, x):
                    out = self.m(x)
                    return out[0] if isinstance(out, (list, tuple)) else out

            macs, params = profile(Wrapper(model), inputs=(dummy_input,), verbose=False)
            params_m = params / 1e6
            macs_g = macs / 1e9
            # TFLOPS = 2 * MACs / 10^12 (Assuming multiply-accumulate is 2 operations)
            tflops = (2 * macs) / 1e12
        except Exception as e:
            print(f"thop calculation failed: {e}")

    # --- 2. Latency ---
    # Warm-up
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy_input)

    if device.type == 'cuda':
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for _ in range(100):  # Average over 100 runs
            with torch.no_grad():
                _ = model(dummy_input)
        end_event.record()
        torch.cuda.synchronize()
        latency_ms = start_event.elapsed_time(end_event) / 100
    else:
        # CPU Fallback timing
        t0 = time.time()
        for _ in range(50):
            with torch.no_grad():
                _ = model(dummy_input)
        latency_ms = (time.time() - t0) * 1000 / 50

    # --- 3. Inference Memory ---
    im_mb = 0
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model(dummy_input)
        im_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # --- 4. Training Memory (Simulating backward pass) ---
    tm_mb = 0
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model.train()  # Switch back to training mode

        # Check if the model has trainable parameters
        if any(p.requires_grad for p in model.parameters()):
            opt = torch.optim.Adam(model.parameters())
            opt.zero_grad()
            out = model(dummy_input)
            loss = (out[0].mean() if isinstance(out, (list, tuple)) else out.mean())
            loss.backward()
            tm_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            tm_mb = 0  # Frozen models have no training overhead

    model.eval()

    return {
        "Model": model_name,
        "Params (M)": f"{params_m:.2f}",
        "MACs (G)": f"{macs_g:.2f}",
        "TFLOPS": f"{tflops:.4f}",
        "Latency (ms)": f"{latency_ms:.2f}",
        "Inference Mem (MB)": f"{im_mb:.0f}",
        "Training Mem (MB)": f"{tm_mb:.0f}"
    }


def print_table(results):
    """Prints a clean ASCII table for benchmark comparison"""
    if not results:
        return
    headers = list(results[0].keys())
    # Calculate column widths
    widths = [max(len(h), max(len(str(r[h])) for r in results)) + 2 for h in headers]

    border = "+" + "+".join(["-" * w for w in widths]) + "+"

    print("\n" + border)
    header_row = "|" + "|".join([f" {h:<{w - 2}} " for h, w in zip(headers, widths)]) + "|"
    print(header_row)
    print(border)

    for res in results:
        row = "|" + "|".join([f" {str(res[h]):<{w - 2}} " for h, w in zip(headers, widths)]) + "|"
        print(row)
    print(border + "\n")


def main():
    parser = argparse.ArgumentParser(description="Uni-Light Evaluation CLI")
    parser.add_argument("--dataset", type=str, default="brats_africa", choices=["brats2023", "msd", "brats_africa"])
    parser.add_argument("--cohort", type=str, default="glioma", choices=["glioma", "other", "all"],
                        help="BraTS-Africa subset filter (ignored for brats2023/msd)")
    parser.add_argument("--data_dir", type=str, default=None, help="Override dataset directory")
    parser.add_argument("--models", type=str, default="both", choices=["both", "student", "teacher"],
                        help="Which model(s) to evaluate")
    parser.add_argument("--teacher_weights", type=str, default=None, help="Path to teacher checkpoint (.pth)")
    parser.add_argument("--student_weights", type=str, default=None, help="Path to student checkpoint (.pt)")
    parser.add_argument("--fold", type=int, default=4, help="Validation fold index (0-4)")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--no_hd95", action="store_true", help="Skip HD95 computation for faster evaluation")
    parser.add_argument("--no_benchmark", action="store_true", help="Skip efficiency benchmark table")
    parser.add_argument("--output_csv", type=str, default=None, help="Optional CSV path for per-case metrics")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roi_size = (128, 128, 128)

    paths = get_paths(args.dataset, args.fold, args.data_dir, args.teacher_weights, args.student_weights)
    teacher_ckpt_path = paths["teacher_weights"]
    student_ckpt_path = paths["student_weights"]

    _, eval_ds = get_datasets(
        data_dir=paths["data_dir"],
        fold=args.fold,
        num_folds=5,
        seed=42,
        sdf_dir=None,
        roi_size=roi_size,
        dataset_type=args.dataset,
        cohort=args.cohort,
    )

    if hasattr(eval_ds, "case_dirs"):
        labels_seen, spacings_seen, shapes_seen = inspect_metadata(eval_ds.case_dirs)
        print(
            f"Metadata Check (sample) -> GT labels: {labels_seen} | "
            f"Spacings: {spacings_seen} | Shapes: {shapes_seen}"
        )
        if any(sp != (1.0, 1.0, 1.0) for sp in spacings_seen):
            print("WARNING: Non-1mm voxel spacing detected; HD95 values are in voxel units, not mm.")

    eval_loader = torch.utils.data.DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    models = {}
    if args.models in ("both", "teacher"):
        if not os.path.exists(teacher_ckpt_path):
            raise FileNotFoundError(f"Teacher weights not found: {teacher_ckpt_path}")
        teacher = get_teacher_model(device)
        models["Teacher (ResUNet)"] = load_teacher_weights(teacher, teacher_ckpt_path, device)

    if args.models in ("both", "student"):
        if not os.path.exists(student_ckpt_path):
            raise FileNotFoundError(f"Student weights not found: {student_ckpt_path}")
        # DS is disabled here to measure actual inference latency and predictions in production
        student = LATUPStudent(in_channels=4, out_channels=3, base_filters=16, deep_supervision=False).to(device)
        ckpt = torch.load(student_ckpt_path, map_location=device, weights_only=False)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        missing, _ = student.load_state_dict(sd, strict=False)
        assert not missing, f"Missing student state_dict keys: {missing}"
        student.eval()
        ep = ckpt.get("epoch", "?") if isinstance(ckpt, dict) else "?"
        bd = ckpt.get("best_dice", 0.0) if isinstance(ckpt, dict) else 0.0
        print(f"Student weights loaded from {student_ckpt_path} (Epoch {ep}, Val Dice={bd:.4f})")
        models["Student (UniLight)"] = student

    summaries = {}
    all_rows = []
    for model_name, model in models.items():
        summary, records = evaluate_model(
            model, eval_loader, device, roi_size=roi_size, compute_hd95=not args.no_hd95, desc=model_name
        )
        summaries[model_name] = summary
        for r in records:
            all_rows.append({"model": model_name, **r})

    title = f"{args.dataset} ({args.cohort})" if args.dataset == "brats_africa" else f"{args.dataset} (Fold {args.fold} Val)"
    print_summary(summaries, title)

    if args.output_csv and all_rows:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Saved per-case results to {args.output_csv}")

    if not args.no_benchmark:
        print("\n===== Comprehensive Efficiency Benchmark =====")
        bench_results = [
            benchmark_model(model, model_name, input_size=(1, 4, *roi_size), device=device)
            for model_name, model in models.items()
        ]
        # Print final comparison table
        print_table(bench_results)


if __name__ == "__main__":
    main()
