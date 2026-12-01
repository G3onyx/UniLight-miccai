import argparse
import os
import random
import time

import numpy as np
import torch

# Hyperparameters
SEED = 42
NUM_FOLDS = 5
ROI_SIZE = (128, 128, 128)
TRAINING_BATCH_SIZE = 2
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5


def build_base_parser(description="", default_dataset="brats2023", allow_all_folds=False):
    """Shared CLI arguments across everything"""
    parser = argparse.ArgumentParser(description=description)
    dataset_choices = ["brats2023", "msd", "brats_africa"] if allow_all_folds else ["brats2023", "msd"]
    parser.add_argument("--dataset", type=str, default=default_dataset, choices=dataset_choices)
    parser.add_argument("--data_dir", type=str, default=None, help="Override dataset directory")
    parser.add_argument("--epochs", type=int, default=100)
    if allow_all_folds:
        parser.add_argument("--fold", type=str, default="4", choices=["0", "1", "2", "3", "4", "all"], help="Validation fold index (0-4) or 'all'")
    else:
        parser.add_argument("--fold", type=int, default=4, choices=range(5), help="Validation fold index (0-4)")
    return parser


def get_paths(dataset_type, fold=4, data_dir=None, teacher_weights=None, student_weights=None):
    # Local fallback
    if not data_dir:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        defaults = {
            "brats2023": os.path.join(base_dir, "data", "brats2023", "Training"),
            "brats_africa": os.path.join(base_dir, "data", "brats_africa"),
            "msd": os.path.join(base_dir, "data", "msd", "Task01_BrainTumour"),
        }
        data_dir = defaults[dataset_type]

    # Cross-dataset evaluation (e.g. BraTS-Africa) uses checkpoints trained on BraTS2023
    teacher_save_dir = f"./teacher_results_{dataset_type}_fold_{fold}"
    student_save_dir = f"./kd_results_{dataset_type}_fold_{fold}"

    default_teacher = os.path.join(teacher_save_dir, "best_teacher.pth")
    if not os.path.exists(default_teacher):
        default_teacher = "./teacher_results_brats2023_fold_4/best_teacher.pth"

    default_student = os.path.join(student_save_dir, "best_student.pt")
    if not os.path.exists(default_student):
        default_student = "./kd_results_brats2023_fold_4/best_student.pt"

    return {
        "data_dir": data_dir,
        "teacher_save_dir": teacher_save_dir,
        "student_save_dir": student_save_dir,
        "teacher_weights": teacher_weights or default_teacher,
        "student_weights": student_weights or default_student,
        "is_kaggle": os.path.exists("/kaggle/input")
    }


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    }


def set_rng_state(state):
    if state is None:
        return False

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())

    cuda_states = state.get("torch_cuda")
    if cuda_states is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint contains CUDA RNG state, but CUDA is unavailable.")
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError("CUDA device count differs from checkpoint.")
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])

    return True


def save_checkpoint(checkpoint, path):
    """Write to a temporary file, then atomically replace the previous checkpoint."""
    tmp_path = path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


class KaggleTimeoutGuard:
    def __init__(self, enabled):
        self.enabled = enabled
        self.bailed = False
        self.epoch_durations = []
        self.max_seconds = max(0.0, float(os.environ.get("KAGGLE_MAX_QUOTA_HOURS", 11.8)) * 3600 - 300)
        self.start_time = float(os.environ.get("KAGGLE_SESSION_START", time.time()))

    def should_stop(self, epoch, total_epochs, epoch_start_time):
        if not self.enabled or epoch >= total_epochs:
            return False
        self.epoch_durations.append(time.time() - epoch_start_time)
        avg_time = sum(self.epoch_durations) / len(self.epoch_durations)
        est_next = max(avg_time, max(self.epoch_durations)) * 1.15
        elapsed = time.time() - self.start_time
        remaining = self.max_seconds - elapsed

        if remaining < est_next:
            self.bailed = True
            print(
                f"\n[Safety timeout] Stopping after Epoch {epoch}/{total_epochs}. "
                f"Elapsed: {elapsed / 3600:.2f}h | Remaining buffer: {remaining / 60:.1f}m | "
                f"Est. next epoch: {est_next / 60:.1f}m"
            )
            return True
        return False
