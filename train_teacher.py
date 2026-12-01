import os
import time

import numpy as np
import torch
from tqdm import tqdm

# Import existing modules
from config import get_paths, set_seed, get_rng_state, set_rng_state, save_checkpoint, build_base_parser, TRAINING_BATCH_SIZE, \
    LEARNING_RATE, WEIGHT_DECAY, SEED, KaggleTimeoutGuard
from data.dataset import get_datasets
from eval import evaluate_model
from models.teacher import get_teacher_model
from utils.loss_metrics import WeightedDiceBCELoss, calculate_dice

VAL_INTERVAL = 1


def main():
    # --- 0. Setup ---
    args = build_base_parser("Teacher Training").parse_args()
    paths = get_paths(args.dataset, args.fold, data_dir=args.data_dir)
    os.makedirs(paths["teacher_save_dir"], exist_ok=True)

    BEST_PATH = os.path.join(paths["teacher_save_dir"], "best_teacher.pth")
    LAST_PATH = os.path.join(paths["teacher_save_dir"], "last_teacher.pth")

    print(f"Environment: {'Kaggle' if paths['is_kaggle'] else 'Local'}")
    print(f"Dataset: {args.dataset} | Fold: {args.fold} | Data Dir: {paths['data_dir']}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed()

    # --- 1. Data Loading ---
    # sdf_dir is set to None because the Teacher model does not require Boundary Loss/SDFs
    train_ds, val_ds = get_datasets(
        data_dir=paths["data_dir"],
        fold=args.fold
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=TRAINING_BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True
    )

    # --- 2. Model Initialization ---
    # Initializes the standard MONAI U-Net defined in teacher.py
    model = get_teacher_model(device)

    # Calculate and display parameter count
    params = sum(p.numel() for p in model.parameters())
    print(f"Teacher Initialized. Total Params: {params / 1e6:.2f} M")

    # --- 3. Optimizer & Loss ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Standard cosine annealing scheduler for segmentation tasks
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Teacher uses standard Supervised Loss (Dice + BCE)
    loss_function = WeightedDiceBCELoss(weights=[1.0, 1.0, 3.0])

    # --- 4. Training Loop ---
    best_dice = 0.0
    start_epoch = 1

    # Resume training logic
    if os.path.exists(LAST_PATH):
        print(f"Resuming training from checkpoint: {LAST_PATH}")
        ckpt = torch.load(LAST_PATH, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        else:
            scheduler.step(ckpt["epoch"])
            print("Warning: legacy checkpoint has no scheduler state, position reconstructed from epoch.")
        if not set_rng_state(ckpt.get("rng_state")):
            set_seed(SEED + ckpt['epoch'])
            print("Warning: legacy checkpoint has no RNG state, using a deterministic new RNG sequence.")
        start_epoch = ckpt['epoch'] + 1
        best_dice = ckpt.get('best_dice', 0.0)

    # Training Loop
    timeout_guard = KaggleTimeoutGuard(enabled=paths["is_kaggle"])
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        model.train()
        epoch_loss = 0.0
        train_dices = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for batch in pbar:
            # Dataset returns: [image, label, sdf, case_name]
            # Note: Teacher model ignores SDF and case_name
            images, labels, _, _ = batch
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)

            # Calculate Loss (Supervised only)
            loss = loss_function(outputs, labels)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            # Calculate Training Dice for real-time monitoring
            with torch.no_grad():
                preds = (torch.sigmoid(outputs) > 0.5).float()
                train_dices.append(calculate_dice(preds, labels))

            pbar.set_postfix({'Loss': f"{loss.item():.4f}", 'Dice': f"{float(np.mean(train_dices[-1])):.3f}"})

        # Update learning rate
        scheduler.step()
        epoch_loss /= len(train_loader)

        # --- Validation Loop ---
        if epoch % VAL_INTERVAL == 0:
            metrics, _ = evaluate_model(model, val_loader, device, compute_hd95=False)
            mean_val_dice = metrics["avg_dice"]

            # Performance Logging by Channel
            print(f"\nEvaluation for Epoch {epoch}:")
            print(f"  Average Train Loss: {epoch_loss:.4f}")
            print(
                f"  Average Val Dice : {mean_val_dice:.4f} "
                f"(WT={metrics['wt_dice']:.3f}, TC={metrics['tc_dice']:.3f}, ET={metrics['et_dice']:.3f})"
            )

            # Update Best Model
            if mean_val_dice > best_dice:
                best_dice = mean_val_dice

                save_checkpoint({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_dice": float(best_dice),
                }, BEST_PATH)

                print(f"New Best Teacher Saved! Score: ({best_dice:.4f})")

        # Save Last Checkpoint (for potential resumption)
        save_checkpoint({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_dice": float(best_dice),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng_state": get_rng_state(),
        }, LAST_PATH)

        # Safety timeout check
        if timeout_guard.should_stop(epoch, args.epochs, epoch_start):
            break

    if not timeout_guard.bailed:
        print(f"\nTeacher Training Completed! Highest Val Dice achieved: {best_dice:.4f}")


if __name__ == "__main__":
    main()
