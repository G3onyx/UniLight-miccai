import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import get_paths, set_seed, get_rng_state, set_rng_state, save_checkpoint
from data.dataset import get_datasets
from eval import evaluate_model, benchmark_model, print_table
from models.student import LATUPStudent
from models.teacher import get_teacher_model, load_teacher_weights
from utils.loss_metrics import (
    WeightedDiceBCELoss, DWKDLoss, BoundaryLoss,
    calculate_dice
)

# ============================================================
# 1. Core Configuration
# ============================================================
parser = argparse.ArgumentParser(description="Student Training")
parser.add_argument("--dataset", type=str, default="brats2023", choices=["brats2023", "msd"])
parser.add_argument("--data_dir", type=str, default=None, help="Override dataset directory")
parser.add_argument("--teacher_weights", type=str, default=None, help="Override teacher weights path")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--fold", type=int, default=4)
args = parser.parse_args()

DATASET_TYPE = args.dataset  # Choose "brats2023" or "msd"
CURRENT_FOLD = args.fold  # from [0,4]
NUM_FOLDS = 5
SEED = 42

TOTAL_EPOCHS = args.epochs
BATCH_SIZE = 2
LR = 1e-4
ROI_SIZE = (128, 128, 128)
VAL_INTERVAL = 5
TEMPERATURE = 3.0

# Loss Weights
ALPHA_TASK = 0.6
BETA_DWKD = 0.2
USE_RCE = True
GAMMA_RCE = 0.1
RCE_T = 0.9
USE_BOUNDARY = True
BOUNDARY_WEIGHT = 0.1

# Get paths dynamically
paths = get_paths(DATASET_TYPE, CURRENT_FOLD, args.data_dir, args.teacher_weights)
DATA_DIR = paths["data_dir"]
TEACHER_WEIGHTS = paths["teacher_weights"]
SAVE_DIR = paths["student_save_dir"]

SDF_DIR = os.path.join(SAVE_DIR, "sdfs")
os.makedirs(SDF_DIR, exist_ok=True)

BEST_PATH = os.path.join(SAVE_DIR, "best_student.pt")
LAST_PATH = os.path.join(SAVE_DIR, "last_student.pth")
IS_KAGGLE = paths["is_kaggle"]

print(f"Environment: {'Kaggle' if IS_KAGGLE else 'Local'}")
print(f"Dataset: {DATASET_TYPE} | Fold: {CURRENT_FOLD} | Data Dir: {DATA_DIR} | Teacher Weights: {TEACHER_WEIGHTS}")

# ============================================================
# 2. Randomness and Environment Initialization
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
set_seed(SEED)


# ============================================================
# 4. Main Training Pipeline
# ============================================================
def main():
    train_ds, val_ds = get_datasets(
        data_dir=DATA_DIR,
        fold=CURRENT_FOLD,
        num_folds=NUM_FOLDS,
        seed=SEED,
        sdf_dir=SDF_DIR,
        roi_size=ROI_SIZE
    )

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2,
                                               pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    # --- Model Initialization ---
    teacher_model = get_teacher_model(device)
    teacher_model = load_teacher_weights(teacher_model, TEACHER_WEIGHTS, device)

    student_model = LATUPStudent(in_channels=4, out_channels=3, base_filters=16, deep_supervision=True).to(device)
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=LR, weight_decay=1e-5)

    # --- Loss Functions ---
    task_loss_fn = WeightedDiceBCELoss(weights=[1.0, 1.0, 3.0])
    dwkd_loss_fn = DWKDLoss(temperature=TEMPERATURE, use_rce=USE_RCE, rce_t=RCE_T)
    boundary_loss_fn = BoundaryLoss()

    # --- Resume Training Logic ---
    start_epoch = 1
    best_dice = 0.0

    if os.path.exists(LAST_PATH):
        ckpt = torch.load(LAST_PATH, map_location=device, weights_only=False)
        student_model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_dice = ckpt.get('best_dice', 0.0)
        if not set_rng_state(ckpt.get('rng_state')):
            set_seed(SEED + ckpt['epoch'])
            print("Warning: legacy checkpoint has no RNG state, using a deterministic new RNG sequence.")

    print(f"Starting training: Epoch {start_epoch} - {TOTAL_EPOCHS}, Best Dice: {best_dice:.4f}")

    # Session timeout setup
    safety_timeout = False
    epoch_durations = []
    max_session_seconds = max(0.0, float(os.environ.get("KAGGLE_MAX_QUOTA_HOURS", 11.5)) * 3600 - 300)
    session_start_time = float(os.environ.get("KAGGLE_SESSION_START", time.time()))

    # --- Training Loop ---
    for epoch in range(start_epoch, TOTAL_EPOCHS + 1):
        epoch_start_time = time.time()

        student_model.train()
        epoch_loss = 0.0
        train_dices = []
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{TOTAL_EPOCHS}')

        for batch in pbar:
            images, labels, sdfs, _ = batch
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            sdfs = sdfs.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.no_grad():
                teacher_outputs = teacher_model(images)

            student_outputs = student_model(images)

            # Deep Supervision
            if isinstance(student_outputs, (list, tuple)):
                logits_main = student_outputs[0]
                logits_d2 = student_outputs[1]
                logits_d3 = student_outputs[2]

                # Main Task Loss
                L_task = task_loss_fn(logits_main, labels)
                L_dwkdl, L_rce = dwkd_loss_fn(logits_main, teacher_outputs)

                L_boundary = torch.tensor(0.0, device=device)
                if USE_BOUNDARY:
                    L_boundary = boundary_loss_fn(logits_main, labels, precomputed_sdfs=sdfs)

                loss_main = ALPHA_TASK * L_task + \
                            BETA_DWKD * L_dwkdl + \
                            (GAMMA_RCE * L_rce if USE_RCE else 0.0) + \
                            (BOUNDARY_WEIGHT * L_boundary if USE_BOUNDARY else 0.0)

                # Auxiliary Losses for DS
                labels_d2 = F.interpolate(labels, scale_factor=0.5, mode='nearest')
                loss_d2 = ALPHA_TASK * task_loss_fn(logits_d2, labels_d2)

                labels_d3 = F.interpolate(labels, scale_factor=0.25, mode='nearest')
                loss_d3 = ALPHA_TASK * task_loss_fn(logits_d3, labels_d3)

                loss = loss_main + 0.5 * loss_d2 + 0.25 * loss_d3

                probs = torch.sigmoid(logits_main)

            else:
                # No Deep Supervision
                L_task = task_loss_fn(student_outputs, labels)
                L_dwkdl, L_rce = dwkd_loss_fn(student_outputs, teacher_outputs)

                L_boundary = torch.tensor(0.0, device=device)
                if USE_BOUNDARY:
                    L_boundary = boundary_loss_fn(student_outputs, labels, precomputed_sdfs=sdfs)

                loss = ALPHA_TASK * L_task + \
                       BETA_DWKD * L_dwkdl + \
                       (GAMMA_RCE * L_rce if USE_RCE else 0.0) + \
                       (BOUNDARY_WEIGHT * L_boundary if USE_BOUNDARY else 0.0)

                probs = torch.sigmoid(student_outputs)

            loss.backward()
            optimizer.step()

            with torch.no_grad():
                preds = (probs > 0.5).float()
                train_dices.append(calculate_dice(preds, labels))

            epoch_loss += loss.item()
            pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'Dice': f'{np.mean(train_dices[-1]):.3f}'})

        epoch_loss /= max(len(train_loader), 1)
        mean_train_dice = float(np.mean([np.mean(d) for d in train_dices])) if train_dices else 0.0

        # --- Validation ---
        if epoch % VAL_INTERVAL == 0 or epoch == 1:
            metrics, _ = evaluate_model(student_model, val_loader, device, roi_size=ROI_SIZE, compute_hd95=True)
            mean_val_dice = metrics["avg_dice"]
            mean_val_hd95 = metrics["avg_hd95"]

            print(f'Epoch {epoch}:')
            print(f'  Train Loss={epoch_loss:.4f}, Dice={mean_train_dice:.4f}')
            print(
                f'  Val Dice={mean_val_dice:.4f} '
                f'(WT={metrics["wt_dice"]:.4f}, TC={metrics["tc_dice"]:.4f}, ET={metrics["et_dice"]:.4f})'
            )
            print(f'  Val HD95={mean_val_hd95:.2f}')

            # Save Best Model
            if mean_val_dice > best_dice:
                best_dice = mean_val_dice
                save_checkpoint({
                    'epoch': epoch,
                    'model_state_dict': student_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_dice': float(best_dice),
                }, BEST_PATH)
                print(f'Saving Best Model: {best_dice:.4f}')
            else:
                print(f'(Best was {best_dice:.4f})')

        # Save Last Checkpoint
        save_checkpoint({
            'epoch': epoch,
            'model_state_dict': student_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_dice': float(best_dice),
            'rng_state': get_rng_state(),
        }, LAST_PATH)

        # Safety timeout check
        if IS_KAGGLE:
            epoch_durations.append(time.time() - epoch_start_time)
            avg_epoch_time = sum(epoch_durations) / len(epoch_durations)
            est_next_epoch = max(avg_epoch_time, max(epoch_durations)) * 1.15
            elapsed_session = time.time() - session_start_time
            remaining_session = max_session_seconds - elapsed_session

            if epoch < TOTAL_EPOCHS and remaining_session < est_next_epoch:
                safety_timeout = True
                print(
                    f"\n[Safety timeout] Stopping after Epoch {epoch}/{TOTAL_EPOCHS}. "
                    f"Elapsed: {elapsed_session / 3600:.2f}h | "
                    f"Remaining buffer: {remaining_session / 60:.1f}m | "
                    f"Est. next epoch: {est_next_epoch / 60:.1f}m"
                )
                break

    if not safety_timeout:
        print(f"\nTraining Complete! Best Dice: {best_dice:.4f}")

        dummy_shape = (1, 4, *ROI_SIZE)
        print("\n===== Comprehensive Efficiency Benchmark =====")

        # Benchmark Teacher
        res_t = benchmark_model(teacher_model, "Teacher (UNet)", dummy_shape, device)

        # Benchmark Student
        # Note: DS is disabled here to measure actual inference latency in production
        student_model_eval = LATUPStudent(in_channels=4, out_channels=3, base_filters=16, deep_supervision=False).to(
            device)
        student_model_eval.load_state_dict(student_model.state_dict(), strict=False)
        res_s = benchmark_model(student_model_eval, "Student (LATUP)", dummy_shape, device)

        # Print final comparison table
        print_table([res_t, res_s])


if __name__ == "__main__":
    main()
