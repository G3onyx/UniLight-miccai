import glob
import os

import nibabel as nib
import numpy as np
import torch
from sklearn.model_selection import KFold
from torch.utils.data import Dataset
from tqdm import tqdm

from config import NUM_FOLDS, SEED, ROI_SIZE
from data.augmentations import get_augmentation
from utils.loss_metrics import BoundaryLoss


# KFold Splitting
def get_5fold_split(data_dir, fold, num_folds=NUM_FOLDS, seed=SEED):
    # Search for imagesTr (Characteristic of MSD dataset)
    search_path = os.path.join(data_dir, "**/imagesTr")
    found_dirs = glob.glob(search_path, recursive=True)

    case_list = []
    actual_root = data_dir
    mode = "Unknown"

    # --- Mode A: MSD ---
    if found_dirs:
        mode = "MSD"
        images_dir = found_dirs[0]
        actual_root = os.path.dirname(images_dir)  # MSD Root Directory

        if os.path.exists(images_dir):
            raw_files = os.listdir(images_dir)
            # MSD stores the filenames in the case list
            case_list = sorted([
                f for f in raw_files
                if (f.endswith('.nii.gz') or f.endswith('.nii')) and not f.startswith('.')
            ])

    # --- Mode B: BraTS 2023 ---
    else:
        mode = "BraTS"
        actual_root = data_dir

        if os.path.exists(actual_root):
            raw_items = os.listdir(actual_root)
            # BraTS stores the full folder paths in the case list
            case_list = sorted([
                os.path.join(actual_root, d)
                for d in raw_items
                if os.path.isdir(os.path.join(actual_root, d)) and not d.startswith('.')
            ])

    # --- Validation ---
    if not case_list:
        raise FileNotFoundError(f"No valid data found in {data_dir} (Neither BraTS nor MSD matched)")

    print(f"Total Cases: {len(case_list)} | Mode: {mode}")

    if fold == "all":
        return actual_root, [], case_list, mode

    # --- KFold Splitting ---
    fold_idx = int(fold)
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=seed)
    folds = list(kf.split(case_list))

    if fold_idx >= num_folds:
        raise ValueError(f"Fold index {fold_idx} out of range (max {num_folds - 1})")

    train_idx, val_idx = folds[fold_idx]
    train_cases = [case_list[i] for i in train_idx]
    val_cases = [case_list[i] for i in val_idx]

    # Return mode for the factory function to use
    return actual_root, train_cases, val_cases, mode


def find_nii_adaptive(case_dir, mode: str) -> str | None:
    # BraTS2023 Specific: Recursively find specific modality files.
    all_files = []
    for root, _, files in os.walk(case_dir):
        for f in files:
            if f.endswith(('.nii', '.nii.gz')):
                all_files.append(os.path.join(root, f))

    if not all_files:
        return None

    patterns = {
        'flair': ['-t2f', 'flair'],
        't1': ['-t1n', 't1.'],
        't1ce': ['-t1c', 't1ce', 't1gd'],
        't2': ['-t2w', 't2.'],
        'seg': ['-seg', 'seg']
    }

    candidates = []
    for f_path in all_files:
        f_name = os.path.basename(f_path).lower()
        # Exclusion logic to prevent mismatching T1/T1c and T2/Flair
        if mode == 't1' and any(x in f_name for x in ['t1c', 't1ce', 't1gd']):
            continue
        if mode == 't2' and any(x in f_name for x in ['flair', 't2f']):
            continue

        if any(k in f_name for k in patterns[mode]):
            candidates.append(f_path)

    if not candidates:
        return None

    # Priority matching for specific naming conventions
    primary = {'flair': '-t2f', 't1': '-t1n', 't1ce': '-t1c', 't2': '-t2w', 'seg': '-seg'}
    for c in candidates:
        if primary[mode] in os.path.basename(c).lower():
            return c
    return candidates[0]


def discover_brats_africa_cases(data_dir, cohort="glioma"):
    """
    Discover BraTS-Africa patient folders and filter by cohort subfolder ('glioma', 'other', 'all').
    Expected dataset layout:
        <data_dir>/
            95_Glioma/BraTS-SSA-XXXXX-000/
            51_OtherNeoplasms/BraTS-SSA-XXXXX-000/
    """
    cohort = cohort.lower()
    if cohort not in {"glioma", "other", "all"}:
        raise ValueError(f"Invalid BraTS-Africa cohort '{cohort}'. Expected 'glioma', 'other', or 'all'.")

    norm_dir = os.path.normpath(os.path.abspath(data_dir))
    base_parent = os.path.dirname(norm_dir)

    cohorts = {"glioma": [], "other": [], "all": []}
    for root, _, files in os.walk(norm_dir):
        if not any(f.endswith((".nii", ".nii.gz")) and "seg" in f.lower() for f in files):
            continue

        cohorts["all"].append(root)
        rel_path = os.path.relpath(root, base_parent).lower()
        if "other" in rel_path or "neoplasm" in rel_path:
            cohorts["other"].append(root)
        elif "glioma" in rel_path:
            cohorts["glioma"].append(root)

    if not cohorts["all"]:
        raise FileNotFoundError(f"No BraTS-Africa segmentation volumes found under {data_dir}")

    selected = sorted(cohorts[cohort])

    if not selected:
        raise FileNotFoundError(
            f"No cases matched cohort='{cohort}' in {data_dir} "
            f"(Total={len(cohorts['all'])}, Glioma={len(cohorts['glioma'])}, Other={len(cohorts['other'])})"
        )

    print(
        f"BraTS-Africa Cases ({cohort}): {len(selected)} "
        f"[Total={len(cohorts['all'])}, Glioma={len(cohorts['glioma'])}, Other={len(cohorts['other'])}]"
    )
    return selected


def precompute_sdfs_unified(data_dir, case_list, out_dir, mode, roi_size=(128, 128, 128)) -> None:
    # Unified Signed Distance Function (SDF) precomputation supporting both MSD and BraTS modes.
    os.makedirs(out_dir, exist_ok=True)
    td, th, tw = roi_size

    for case_item in tqdm(case_list, desc="SDF Precomputing"):
        # 1. Determine Segmentation Path and Case Name
        if mode == "MSD":
            # MSD: case_item is the filename
            case_name = case_item.replace('.nii.gz', '').replace('.nii', '')
            seg_path = os.path.join(data_dir, "labelsTr", case_item)
            if not os.path.exists(seg_path):
                seg_path = os.path.join(data_dir, "labels", case_item)  # Compatibility check
        else:
            # BraTS: case_item is the folder path
            case_name = os.path.basename(case_item.rstrip('/'))
            seg_path = find_nii_adaptive(case_item, 'seg')

        out_path = os.path.join(out_dir, case_name + '.npz')

        # 2. Check Cache
        if os.path.exists(out_path):
            try:
                with np.load(out_path) as d:
                    _ = d['sdfs']
                continue
            except Exception:
                os.remove(out_path)  # Redo corrupted files

        if not seg_path or not os.path.exists(seg_path):
            continue

        # 3. Read Segmentation and process
        try:
            seg = nib.load(seg_path).get_fdata().astype(np.int16)
        except Exception:
            continue

        # Label Mapping Logic
        if mode == "MSD":
            # MSD: 1:ED, 2:NCR, 3:ET -> WT(1+2+3), TC(2+3), ET(3)
            wt = ((seg == 1) | (seg == 2) | (seg == 3)).astype(np.uint8)
            tc = ((seg == 2) | (seg == 3)).astype(np.uint8)
            et = (seg == 3).astype(np.uint8)
        else:
            # BraTS 2023: 1:NCR, 2:ED, 3:ET -> WT(1+2+3), TC(1+3), ET(3)
            wt = ((seg == 1) | (seg == 2) | (seg == 3)).astype(np.uint8)
            tc = ((seg == 1) | (seg == 3)).astype(np.uint8)
            et = (seg == 3).astype(np.uint8)

        # Unified Transpose to (Channel, D, H, W)
        seg_3ch = np.stack([wt, tc, et], axis=0)  # (3, H, W, D)
        seg_3ch = np.transpose(seg_3ch, (0, 3, 1, 2))

        # Pad & Crop to ROI size
        _, d, h, w = seg_3ch.shape
        pd, ph, pw = max(0, td - d), max(0, th - h), max(0, tw - w)
        if pd or ph or pw:
            seg_3ch = np.pad(seg_3ch,
                             ((0, 0), (pd // 2, pd - pd // 2), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
        _, d, h, w = seg_3ch.shape
        sd, sh, sw = (d - td) // 2, (h - th) // 2, (w - tw) // 2
        seg_roi = seg_3ch[:, sd:sd + td, sh:sh + th, sw:sw + tw]

        # Compute SDF (stored as float16 to save space)
        sdfs = np.zeros_like(seg_roi, dtype=np.float16)
        for ci in range(3):
            sdfs[ci] = BoundaryLoss.compute_sdf_np(seg_roi[ci]).astype(np.float16)

        np.savez_compressed(out_path, sdfs=sdfs)


class _BaseSegmentationDataset(Dataset):
    def __init__(self, sdf_dir=None, roi_size=ROI_SIZE, transform=None):
        self.sdf_dir = sdf_dir
        self.roi_size = roi_size
        self.transform = transform

    @staticmethod
    def _zscore_nonzero(img: np.ndarray) -> np.ndarray:
        mask = img != 0
        if mask.any():
            v = img[mask]
            img[mask] = (v - v.mean()) / (v.std() + 1e-8)
        return img.astype(np.float32)

    @staticmethod
    def _format_labels(wt: np.ndarray, tc: np.ndarray, et: np.ndarray) -> np.ndarray:
        # (3, H, W, D) -> (3, D, H, W)
        seg_3ch = np.stack([wt, tc, et], axis=0)
        return np.transpose(seg_3ch, (0, 3, 1, 2))

    @staticmethod
    def _map_labels(seg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError()

    def _pad_crop(self, data: np.ndarray) -> np.ndarray:
        c, d, h, w = data.shape
        td, th, tw = self.roi_size
        pd, ph, pw = max(0, td - d), max(0, th - h), max(0, tw - w)
        if pd or ph or pw:
            data = np.pad(data, ((0, 0), (pd // 2, pd - pd // 2), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
        _, d, h, w = data.shape
        sd, sh, sw = (d - td) // 2, (h - th) // 2, (w - tw) // 2
        return data[:, sd:sd + td, sh:sh + th, sw:sw + tw]

    def _load_sdf(self, case_name, seg_3ch: np.ndarray) -> np.ndarray:
        sdf = np.zeros_like(seg_3ch)
        if self.sdf_dir:
            sdf_path = os.path.join(self.sdf_dir, f"{case_name}.npz")
            if os.path.exists(sdf_path):
                try:
                    sdf = np.load(sdf_path)['sdfs'].astype(np.float32)
                except Exception:
                    pass
        return sdf

    def _finalize_sample(self, image: np.ndarray, seg_3ch: np.ndarray, case_name) -> tuple:
        """Apply ROI crop/pad, load SDF, run optional training augmentations, and convert to tensors"""
        image = self._pad_crop(image)
        seg_3ch = self._pad_crop(seg_3ch)
        sdf = self._load_sdf(case_name, seg_3ch)

        if self.transform is not None:
            image, seg_3ch, sdf = self.transform(image, seg_3ch, sdf)

        return (
            torch.FloatTensor(image.copy()),
            torch.FloatTensor(seg_3ch.copy()),
            torch.FloatTensor(sdf.copy()),
            case_name
        )


# BraTS 2023 Dataset
class BraTS2023Dataset(_BaseSegmentationDataset):
    def __init__(self, case_dirs, sdf_dir=None, roi_size=ROI_SIZE, transform=None):
        super().__init__(
            sdf_dir=sdf_dir,
            roi_size=roi_size,
            transform=transform
        )
        self.case_dirs = case_dirs

    def __len__(self):
        return len(self.case_dirs)

    @staticmethod
    def _map_labels(seg):
        wt = ((seg == 1) | (seg == 2) | (seg == 3)).astype(np.float32)
        tc = ((seg == 1) | (seg == 3)).astype(np.float32)
        et = (seg == 3).astype(np.float32)
        return wt, tc, et

    def __getitem__(self, index: int) -> tuple:
        case_dir = self.case_dirs[index]
        case_name = os.path.basename(case_dir.rstrip('/'))

        # Load 4 modalities (FLAIR, T1, T1CE, T2)
        modalities = []
        for mod in ['flair', 't1', 't1ce', 't2']:
            f = find_nii_adaptive(case_dir, mod)
            if not f:
                raise FileNotFoundError(f"Missing {mod} in {case_dir}")
            img = nib.load(f).get_fdata().astype(np.float32)
            modalities.append(self._zscore_nonzero(img))

        # Stack & Transpose: (4, H, W, D) -> (4, D, H, W)
        image = np.transpose(np.stack(modalities, axis=0), (0, 3, 1, 2))

        # Process Segmentation
        seg_file = find_nii_adaptive(case_dir, 'seg')
        if not seg_file:
            raise FileNotFoundError(f"Missing seg in {case_dir}")
        seg = nib.load(seg_file).get_fdata().astype(np.int16)
        seg_3ch = self._format_labels(*self._map_labels(seg))

        return self._finalize_sample(image, seg_3ch, case_name)


# BraTS-Africa Dataset
class BraTSAfricaDataset(BraTS2023Dataset):
    def __init__(self, data_dir_or_cases, cohort="glioma", sdf_dir=None, roi_size=ROI_SIZE, transform=None):
        if isinstance(data_dir_or_cases, (str, os.PathLike)):
            case_dirs = discover_brats_africa_cases(data_dir_or_cases, cohort=cohort)
        else:
            case_dirs = list(data_dir_or_cases)

        super().__init__(
            case_dirs=case_dirs,
            sdf_dir=sdf_dir,
            roi_size=roi_size,
            transform=transform
        )
        self.cohort = cohort

    @staticmethod
    def _map_labels(seg):
        et_mask = (seg == 3) | (seg == 4)
        wt = ((seg == 1) | (seg == 2) | et_mask).astype(np.float32)
        tc = ((seg == 1) | et_mask).astype(np.float32)
        et = et_mask.astype(np.float32)
        return wt, tc, et


# MSD Dataset
class MSDBTSDataset(_BaseSegmentationDataset):
    def __init__(self, data_dir, case_names, sdf_dir=None, roi_size=ROI_SIZE, transform=None):
        super().__init__(
            sdf_dir=sdf_dir,
            roi_size=roi_size,
            transform=transform
        )
        self.data_dir = data_dir
        self.case_names = case_names

    def __len__(self):
        return len(self.case_names)

    @staticmethod
    def _map_labels(seg):
        wt = ((seg == 1) | (seg == 2) | (seg == 3)).astype(np.float32)
        tc = ((seg == 2) | (seg == 3)).astype(np.float32)
        et = (seg == 3).astype(np.float32)
        return wt, tc, et

    def __getitem__(self, index: int):
        name = self.case_names[index]
        img_path = os.path.join(self.data_dir, "imagesTr", name)

        try:
            img_data = nib.load(img_path).get_fdata().astype(np.float32)
        except Exception:
            raise FileNotFoundError(f"Read error: {img_path}")

        # MSD Handling: (H,W,D,4) -> (4,D,H,W)
        if img_data.ndim == 4 and img_data.shape[-1] == 4:
            for c in range(4):
                img_data[..., c] = self._zscore_nonzero(img_data[..., c])
            # (H,W,D,C) -> (C,D,H,W) mapping to 3,2,0,1
            image = np.transpose(img_data, (3, 2, 0, 1))
        else:
            raise ValueError(f"Unexpected shape for MSD input: {img_data.shape}")

        # Process Segmentation
        seg_path = os.path.join(self.data_dir, "labelsTr", name)
        if not os.path.exists(seg_path):
            seg_path = os.path.join(self.data_dir, "labels", name)
        seg = nib.load(seg_path).get_fdata().astype(np.int16)

        seg_3ch = self._format_labels(*self._map_labels(seg))

        case_name = name.replace('.nii.gz', '').replace('.nii', '')
        return self._finalize_sample(image, seg_3ch, case_name)


# Auto-selection of Dataset
def get_datasets(data_dir, fold="4", num_folds=NUM_FOLDS, seed=SEED, sdf_dir=None, roi_size=ROI_SIZE,
                 dataset_type=None, cohort="glioma", train_transform=None):
    # Explicit BraTS-Africa evaluation/dataset path
    if dataset_type == "brats_africa":
        eval_ds = BraTSAfricaDataset(
            data_dir,
            cohort=cohort,
            sdf_dir=sdf_dir,
            roi_size=roi_size,
        )
        if sdf_dir:
            precompute_sdfs_unified(data_dir, eval_ds.case_dirs, sdf_dir, "BraTS", roi_size)
        return None, eval_ds

    # 1. Get split and detect mode
    root, train_list, val_list, mode = get_5fold_split(data_dir, fold, num_folds, seed)

    # 2. Precompute SDF if a directory is provided
    if sdf_dir:
        all_cases = train_list + val_list
        precompute_sdfs_unified(root, all_cases, sdf_dir, mode, roi_size)

    # 3. Instantiate specific Dataset class
    train_transform = train_transform or get_augmentation("baseline")
    if mode == "MSD":
        train_ds = MSDBTSDataset(
            root, train_list, sdf_dir=sdf_dir, roi_size=roi_size, transform=train_transform
        )
        val_ds = MSDBTSDataset(
            root, val_list, sdf_dir=sdf_dir, roi_size=roi_size
        )
    elif mode == "BraTS":
        train_ds = BraTS2023Dataset(
            train_list, sdf_dir=sdf_dir, roi_size=roi_size, transform=train_transform
        )
        val_ds = BraTS2023Dataset(
            val_list, sdf_dir=sdf_dir, roi_size=roi_size
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return train_ds, val_ds
