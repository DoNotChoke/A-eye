from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from packages.core.embeddings import ColorHistogramEncoder, l2_normalize
from packages.core.schemas import PersonalObject
from packages.core.vision import Detection
from packages.core.vector_db import PersonalObjectDB
from packages.enrollment.augmentation import generate_variants
from packages.enrollment.pipeline import enroll_object, enroll_object_with_detection
from packages.enrollment.segmentation import BoxSegmenter
from packages.inference.detector import ObjectDetector
from packages.inference.object_search import best_found_candidate, search_detected_objects
from packages.inference.matcher import match_embedding


def make_image(color: tuple[int, int, int], seed: int, size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size, 3), dtype=np.uint8)
    base[:, :] = np.array(color, dtype=np.uint8)
    noise = rng.normal(0, 6, base.shape).astype(np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class FakeDetector(ObjectDetector):
    def detect(self, image: np.ndarray, prompts):
        height, width = image.shape[:2]
        return [Detection(bbox=(8, 8, width - 8, height - 8), score=0.99, label=prompts[0])]


class Milestone1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="aeye_test_"))
        self.encoder = ColorHistogramEncoder(bins_per_channel=8)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def write_views(self, name: str, color: tuple[int, int, int]) -> list[Path]:
        image_dir = self.temp_dir / name
        image_dir.mkdir(parents=True)
        paths = []
        for index in range(5):
            path = image_dir / f"view_{index}.npy"
            np.save(path, make_image(color, seed=index))
            paths.append(path)
        return paths

    def test_l2_normalize_returns_unit_vector(self) -> None:
        vector = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=6)
        np.testing.assert_allclose(vector, np.array([0.6, 0.8], dtype=np.float32))

    def test_vector_db_add_search_and_reload(self) -> None:
        db_path = self.temp_dir / "db"
        db = PersonalObjectDB(db_path, dim=3)
        obj = PersonalObject(label="blue cup", user_id="demo")
        db.add_object(
            obj,
            [
                np.array([1.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.9, 0.1, 0.0], dtype=np.float32),
            ],
            [{"view": "front"}, {"view": "side"}],
        )
        results = db.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), k=2, user_id="demo")
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].label, "blue cup")
        self.assertGreater(results[0].score, 0.99)
        db.close()

        reloaded = PersonalObjectDB(db_path)
        self.assertEqual(reloaded.vector_count, 2)
        loaded_obj = reloaded.get_object(obj.object_id)
        self.assertIsNotNone(loaded_obj)
        self.assertEqual(loaded_obj.label, "blue cup")
        reloaded.close()

    def test_vector_db_appends_embeddings_to_existing_object(self) -> None:
        db = PersonalObjectDB(self.temp_dir / "append_db", dim=3)
        obj = PersonalObject(label="blue cup", user_id="demo")
        object_id = db.add_object(
            obj,
            [np.array([1.0, 0.0, 0.0], dtype=np.float32)],
            [{"view": "front"}],
        )
        added = db.add_embeddings(
            object_id,
            [np.array([0.9, 0.1, 0.0], dtype=np.float32)],
            [{"view": "side"}],
        )
        self.assertEqual(added, 1)
        self.assertEqual(db.vector_count, 2)
        results = db.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), k=2, user_id="demo")
        self.assertEqual(len(results), 2)
        self.assertTrue(all(result.object_id == object_id for result in results))
        db.close()

    def test_enrollment_and_match_finds_personal_object(self) -> None:
        db = PersonalObjectDB(self.temp_dir / "db", dim=self.encoder.dim)
        blue_paths = self.write_views("blue_cup", (35, 90, 220))
        red_paths = self.write_views("red_keys", (210, 45, 45))

        blue_id = enroll_object(blue_paths, "blue cup", db, self.encoder, user_id="demo")
        enroll_object(red_paths, "red keys", db, self.encoder, user_id="demo")

        query = self.encoder.encode_image(make_image((35, 90, 220), seed=99))
        match = match_embedding(
            query,
            db,
            user_id="demo",
            k=5,
            min_similarity=0.90,
            min_valid_neighbors=3,
            min_votes=3,
        )
        self.assertTrue(match.found)
        self.assertEqual(match.object_id, blue_id)
        self.assertEqual(match.label, "blue cup")
        self.assertGreaterEqual(match.votes, 3)
        self.assertGreater(match.confidence, 0.90)
        db.close()

    def test_match_rejects_unknown_object_when_similarity_is_too_low(self) -> None:
        db = PersonalObjectDB(self.temp_dir / "db", dim=self.encoder.dim)
        enroll_object(
            self.write_views("blue_cup", (35, 90, 220)),
            "blue cup",
            db,
            self.encoder,
            user_id="demo",
        )

        unknown = self.encoder.encode_image(make_image((230, 210, 40), seed=123))
        match = match_embedding(
            unknown,
            db,
            user_id="demo",
            k=5,
            min_similarity=0.95,
            min_valid_neighbors=3,
            min_votes=3,
        )
        self.assertFalse(match.found)
        self.assertIn("not enough neighbors", match.reason)
        db.close()

    def test_cli_enroll_and_search(self) -> None:
        db_path = self.temp_dir / "cli_db"
        blue_paths = self.write_views("blue_cup", (35, 90, 220))
        query_path = self.temp_dir / "query.npy"
        np.save(query_path, make_image((35, 90, 220), seed=200))

        enroll_cmd = [
            sys.executable,
            "-m",
            "packages.cli",
            "--db",
            str(db_path),
            "enroll",
            "--label",
            "blue cup",
        ]
        for path in blue_paths:
            enroll_cmd.extend(["--image", str(path)])
        enroll_result = subprocess.run(
            enroll_cmd,
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("Enrolled: blue cup", enroll_result.stdout)

        search_result = subprocess.run(
            [
                sys.executable,
                "-m",
                "packages.cli",
                "--db",
                str(db_path),
                "search",
                "--image",
                str(query_path),
                "--min-similarity",
                "0.90",
            ],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("Found: blue cup", search_result.stdout)

    def test_generate_variants_returns_four_object_views(self) -> None:
        image = make_image((35, 90, 220), seed=300)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[12:52, 14:50] = True
        variants = generate_variants(image, mask, (10, 10, 54, 54))
        self.assertEqual(
            [variant.name for variant in variants],
            ["context_crop", "tight_crop", "mask_blur_background", "mask_gray_background"],
        )
        for variant in variants:
            self.assertEqual(variant.image.ndim, 3)
            self.assertEqual(variant.image.shape[2], 3)

    def test_detection_enrollment_creates_variant_embeddings(self) -> None:
        db = PersonalObjectDB(self.temp_dir / "m2_db", dim=self.encoder.dim)
        image = make_image((35, 90, 220), seed=400)
        object_id, detections = enroll_object_with_detection(
            [image],
            "blue cup",
            ["cup"],
            db,
            self.encoder,
            FakeDetector(),
            BoxSegmenter(),
            user_id="demo",
        )
        self.assertEqual(len(detections), 1)
        self.assertEqual(db.vector_count, 4)
        obj = db.get_object(object_id)
        self.assertIsNotNone(obj)
        self.assertEqual(obj.label, "blue cup")
        db.close()

    def test_detected_object_search_finds_best_candidate(self) -> None:
        db = PersonalObjectDB(self.temp_dir / "m2_search_db", dim=self.encoder.dim)
        image = make_image((35, 90, 220), seed=500)
        enroll_object_with_detection(
            [image],
            "blue cup",
            ["cup"],
            db,
            self.encoder,
            FakeDetector(),
            BoxSegmenter(),
            user_id="demo",
        )
        query = make_image((35, 90, 220), seed=501)
        results = search_detected_objects(
            query,
            ["cup"],
            db,
            self.encoder,
            FakeDetector(),
            BoxSegmenter(),
            user_id="demo",
            k=4,
            min_similarity=0.85,
            min_valid_neighbors=1,
            min_votes=1,
        )
        best = best_found_candidate(results, requested_label="blue cup")
        self.assertIsNotNone(best)
        self.assertTrue(best.match.found)
        self.assertEqual(best.match.label, "blue cup")
        db.close()


if __name__ == "__main__":
    unittest.main()
