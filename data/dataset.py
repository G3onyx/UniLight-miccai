import glob
import os

import nibabel as nib
import numpy as np
import torch
from sklearn.model_selection import KFold
from torch.utils.data import Dataset
from tqdm import tqdm

from data.augmentations import get_augmentation
from utils.loss_metrics import BoundaryLoss


# KFold Splitting
def get_5fold_split(data_dir, fold_idx, num_folds=5, seed=42):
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

    # --- KFold Splitting ---
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=seed)
    folds = list(kf.split(case_list))

    if fold_idx >= num_folds:
        raise ValueError(f"Fold index {fold_idx} out of range (max {num_folds - 1})")

    train_idx, val_idx = folds[fold_idx]
    train_cases = [case_list[i] for i in train_idx]
    val_cases = [case_list[i] for i in val_idx]

    # Return mode for the factory function to use
    return actual_root, train_cases, val_cases, mode


def find_nii_adaptive(case_dir, mode):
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
    """Discover BraTS-Africa patient folders and filter by subfolder ('glioma', 'other', 'all')."""
    cohort = cohort.lower()
    if cohort not in {"glioma", "other", "all"}:
        raise ValueError(f"Invalid BraTS-Africa cohort '{cohort}'. Expected 'glioma', 'other', or 'all'.")

    case_map = {}
    glioma_ids, other_ids = set(), set()

    base_parent = os.path.dirname(os.path.abspath(data_dir.rstrip('/')))
    for root, _, files in os.walk(data_dir):
        if any(f.endswith(('.nii', '.nii.gz')) and 'seg' in f.lower() for f in files):
            case_name = os.path.basename(root.rstrip('/'))
            case_map[case_name] = root
            rel_path = os.path.relpath(os.path.abspath(root), base_parent).lower()
            if "other" in rel_path or "neoplasm" in rel_path:
                other_ids.add(case_name)
            elif "glioma" in rel_path:
                glioma_ids.add(case_name)

    if not case_map:
        raise FileNotFoundError(f"No BraTS-Africa segmentation volumes found under {data_dir}")

    if cohort == "all":
        selected_ids = sorted(case_map.keys())
    elif cohort == "glioma":
        selected_ids = sorted(k for k in case_map if k in glioma_ids)
    else:
        selected_ids = sorted(k for k in case_map if k in other_ids)

    if not selected_ids:
        raise FileNotFoundError(
            f"No cases matched cohort='{cohort}' in {data_dir} "
            f"(Total={len(case_map)}, Glioma={len(glioma_ids)}, Other={len(other_ids)})"
        )

    print(
        f"BraTS-Africa Cases ({cohort}): {len(selected_ids)} "
        f"[Total={len(case_map)}, Glioma={len(glioma_ids)}, Other={len(other_ids)}]"
    )
    return [case_map[k] for k in selected_ids]


def precompute_sdfs_unified(data_dir, case_list, out_dir, mode, roi_size=(128, 128, 128)):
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
    def __init__(self, sdf_dir=None, roi_size=(128, 128, 128), augment=False, return_case_name=False, transform=None):
        self.sdf_dir = sdf_dir
        self.roi_size = roi_size
        self.augment = augment
        self.return_case_name = return_case_name
        if transform is not None:
            self.transform = transform
        elif augment:
            self.transform = get_augmentation("baseline")
        else:
            self.transform = None

    @staticmethod
    def _zscore_nonzero(img):
        mask = img != 0
        if mask.any():
            v = img[mask]
            img[mask] = (v - v.mean()) / (v.std() + 1e-8)
        return img.astype(np.float32)

    def _pad_crop(self, data):
        c, d, h, w = data.shape
        td, th, tw = self.roi_size
        pd, ph, pw = max(0, td - d), max(0, th - h), max(0, tw - w)
        if pd or ph or pw:
            data = np.pad(data, ((0, 0), (pd // 2, pd - pd // 2), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
        _, d, h, w = data.shape
        sd, sh, sw = (d - td) // 2, (h - th) // 2, (w - tw) // 2
        return data[:, sd:sd + td, sh:sh + th, sw:sw + tw]

    def _load_sdf(self, case_name, seg_3ch):
        sdf = np.zeros_like(seg_3ch)
        if self.sdf_dir:
            sdf_path = os.path.join(self.sdf_dir, f"{case_name}.npz")
            if os.path.exists(sdf_path):
                try:
                    sdf = np.load(sdf_path)['sdfs'].astype(np.float32)
                except Exception:
                    pass
        return sdf

    def _finalize_sample(self, image, seg_3ch, sdf, case_name):
        if self.transform is not None:
            image, seg_3ch, sdf = self.transform(image, seg_3ch, sdf)

        ret = [torch.FloatTensor(image.copy()), torch.FloatTensor(seg_3ch.copy()), torch.FloatTensor(sdf.copy())]
        if self.return_case_name:
            ret.append(case_name)
        return tuple(ret)


# BraTS 2023 Dataset
class BraTS2023Dataset(_BaseSegmentationDataset):
    def __init__(self, case_dirs, sdf_dir=None, roi_size=(128, 128, 128), augment=False, return_case_name=False,
                 transform=None):
        super().__init__(
            sdf_dir=sdf_dir,
            roi_size=roi_size,
            augment=augment,
            return_case_name=return_case_name,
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

    def __getitem__(self, index):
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
        image = np.stack(modalities, axis=0)
        image = np.transpose(image, (0, 3, 1, 2))

        # Process Segmentation
        seg_file = find_nii_adaptive(case_dir, 'seg')
        if not seg_file:
            raise FileNotFoundError(f"Missing seg in {case_dir}")
        seg = nib.load(seg_file).get_fdata().astype(np.int16)
        wt, tc, et = self._map_labels(seg)

        # (3, H, W, D) -> (3, D, H, W)
        seg_3ch = np.stack([wt, tc, et], axis=0)
        seg_3ch = np.transpose(seg_3ch, (0, 3, 1, 2))

        image, seg_3ch = self._pad_crop(image), self._pad_crop(seg_3ch)
        sdf = self._load_sdf(case_name, seg_3ch)
        return self._finalize_sample(image, seg_3ch, sdf, case_name)


# BraTS-Africa Dataset
class BraTSAfricaDataset(BraTS2023Dataset):
    def __init__(self, data_dir_or_cases, cohort="glioma", sdf_dir=None, roi_size=(128, 128, 128), augment=False,
                 return_case_name=False, transform=None):
        if isinstance(data_dir_or_cases, (str, os.PathLike)):
            case_dirs = discover_brats_africa_cases(data_dir_or_cases, cohort=cohort)
        else:
            case_dirs = list(data_dir_or_cases)

        super().__init__(
            case_dirs=case_dirs,
            sdf_dir=sdf_dir,
            roi_size=roi_size,
            augment=augment,
            return_case_name=return_case_name,
            transform=transform
        )
        self.cohort = cohort

    @staticmethod
    def _map_labels(seg):
        # Supports BraTS2023 (ET=3) as well as legacy BraTS (ET=4) if present
        et_mask = (seg == 3) | (seg == 4)
        wt = ((seg == 1) | (seg == 2) | et_mask).astype(np.float32)
        tc = ((seg == 1) | et_mask).astype(np.float32)
        et = et_mask.astype(np.float32)
        return wt, tc, et


# MSD Dataset
class MSDBTSDataset(_BaseSegmentationDataset):
    def __init__(self, data_dir, case_names, sdf_dir=None, roi_size=(128, 128, 128), augment=False,
                 return_case_name=False, transform=None):
        super().__init__(
            sdf_dir=sdf_dir,
            roi_size=roi_size,
            augment=augment,
            return_case_name=return_case_name,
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
        seg_3ch = np.stack([wt, tc, et], axis=0)  # (3, H, W, D)
        seg_3ch = np.transpose(seg_3ch, (0, 3, 1, 2))  # (3, D, H, W)
        return seg_3ch

    def __getitem__(self, index):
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

        seg_3ch = self._map_labels(seg)
        image, seg_3ch = self._pad_crop(image), self._pad_crop(seg_3ch)

        case_name = name.replace('.nii.gz', '').replace('.nii', '')
        sdf = self._load_sdf(case_name, seg_3ch)
        return self._finalize_sample(image, seg_3ch, sdf, case_name)


# Auto-selection of Dataset
def get_datasets(data_dir, fold, num_folds=5, seed=42, sdf_dir=None, roi_size=(128, 128, 128),
                 dataset_type=None, cohort="glioma", train_transform=None):
    # Explicit BraTS-Africa evaluation/dataset path
    if dataset_type == "brats_africa":
        eval_ds = BraTSAfricaDataset(
            data_dir,
            cohort=cohort,
            sdf_dir=sdf_dir,
            roi_size=roi_size,
            augment=False,
            return_case_name=True,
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
    if mode == "MSD":
        train_ds = MSDBTSDataset(
            root, train_list, sdf_dir=sdf_dir, roi_size=roi_size,
            augment=True, return_case_name=True, transform=train_transform
        )
        val_ds = MSDBTSDataset(
            root, val_list, sdf_dir=sdf_dir, roi_size=roi_size,
            augment=False, return_case_name=True
        )
    elif mode == "BraTS":
        train_ds = BraTS2023Dataset(
            train_list, sdf_dir=sdf_dir, roi_size=roi_size,
            augment=True, return_case_name=True, transform=train_transform
        )
        val_ds = BraTS2023Dataset(
            val_list, sdf_dir=sdf_dir, roi_size=roi_size,
            augment=False, return_case_name=True
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return train_ds, val_ds
