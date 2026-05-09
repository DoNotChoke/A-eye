from __future__ import annotations

from pathlib import Path

import numpy as np


def solid(color: tuple[int, int, int], seed: int, size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size, 3), dtype=np.uint8)
    base[:, :] = np.array(color, dtype=np.uint8)
    noise = rng.normal(0, 8, base.shape).astype(np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def main() -> int:
    root = Path("data/demo")
    objects = {
        "blue_cup": (35, 90, 220),
        "red_keys": (210, 45, 45),
        "green_box": (40, 170, 85),
    }
    for name, color in objects.items():
        train_dir = root / name
        train_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(5):
            np.save(train_dir / f"view_{idx}.npy", solid(color, seed=idx))
    test_dir = root / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    np.save(test_dir / "blue_cup_new_background.npy", solid(objects["blue_cup"], seed=100))
    np.save(test_dir / "red_keys_new_background.npy", solid(objects["red_keys"], seed=101))
    np.save(test_dir / "unknown_yellow_object.npy", solid((230, 210, 40), seed=102))
    print(f"Wrote demo fixtures under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

