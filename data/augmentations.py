import numpy as np


class BaselineAugmentation3D:

    def __init__(self, flip_prob: float = 0.5, noise_std: float = 0.05):
        self.flip_prob = flip_prob
        self.noise_std = noise_std

    def __call__(self, image: np.ndarray, seg: np.ndarray, sdf: np.ndarray | None = None):
        if np.random.rand() < self.flip_prob:
            image, seg = image[:, ::-1, :, :], seg[:, ::-1, :, :]
            if sdf is not None:
                sdf = sdf[:, ::-1, :, :]
        if np.random.rand() < self.flip_prob:
            image, seg = image[:, :, ::-1, :], seg[:, :, ::-1, :]
            if sdf is not None:
                sdf = sdf[:, :, ::-1, :]
        k = np.random.randint(0, 4)
        if k > 0:
            image = np.rot90(image, k=k, axes=(2, 3))
            seg = np.rot90(seg, k=k, axes=(2, 3))
            if sdf is not None:
                sdf = np.rot90(sdf, k=k, axes=(2, 3))
        # Add intensity noise
        image += np.random.normal(0, self.noise_std, size=image.shape).astype(np.float32)
        return np.ascontiguousarray(image), np.ascontiguousarray(seg), sdf


AUGMENTATION_REGISTRY = {
    "baseline": BaselineAugmentation3D,
}


def get_augmentation(name: str = "baseline", **kwargs):
    if name not in AUGMENTATION_REGISTRY:
        raise ValueError(f"Unknown augmentation '{name}'. Available: {list(AUGMENTATION_REGISTRY.keys())}")
    return AUGMENTATION_REGISTRY[name](**kwargs)
