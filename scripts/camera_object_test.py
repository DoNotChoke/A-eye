from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from packages.core.embeddings import build_encoder
from packages.core.schemas import PersonalObject
from packages.core.vision import crop_image
from packages.core.vector_db import PersonalObjectDB
from packages.enrollment.augmentation import generate_variants
from packages.enrollment.pipeline import build_detected_embedding_batch
from packages.enrollment.segmentation import BoxSegmenter, SAMBoxSegmenter
from packages.inference.detector import YOLOWorldDetector, select_best_detection
from packages.inference.object_search import best_found_candidate, search_detected_objects


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Camera test harness for A-Eye Milestone 2 enrollment/search."
    )
    parser.add_argument("--db", default="data/camera_db")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--encoder", default="openclip", choices=["openclip", "histogram"])
    parser.add_argument("--vector-backend", default="faiss", choices=["faiss", "auto", "numpy"])
    parser.add_argument("--openclip-model", default="ViT-B-16-SigLIP")
    parser.add_argument("--openclip-pretrained", default="webli")
    parser.add_argument("--device", default=None)
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "amp"])
    parser.add_argument("--yolo-model", default="yolov8s-worldv2.pt")
    parser.add_argument("--yolo-conf", type=float, default=0.05)
    parser.add_argument("--yolo-iou", type=float, default=0.50)
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--segmenter", default="box", choices=["box", "sam"])
    parser.add_argument("--sam-checkpoint", default=None)
    parser.add_argument("--sam-model-type", default="vit_b")
    parser.add_argument("--user-id", default="default")
    parser.add_argument(
        "--debug-dir",
        default="data/camera_debug",
        help="Directory for captured frames, bbox overlays, crops, masks, and variants.",
    )
    parser.add_argument(
        "--no-save-debug",
        action="store_true",
        help="Disable debug image saving.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    enroll = subparsers.add_parser("enroll")
    enroll.add_argument("--label", required=True)
    enroll.add_argument(
        "--category-prompts",
        required=True,
        help='Comma-separated detector prompts, e.g. "cup,mug" or "keys,keychain".',
    )
    enroll.add_argument("--allow-ambiguous", action="store_true")

    search = subparsers.add_parser("search")
    search.add_argument(
        "--category-prompts",
        required=True,
        help='Comma-separated detector prompts, e.g. "cup,mug" or "keys,keychain".',
    )
    search.add_argument("--target-label", default=None)
    search.add_argument("--k", type=int, default=5)
    search.add_argument("--min-similarity", type=float, default=0.85)
    search.add_argument("--min-valid-neighbors", type=int, default=1)
    search.add_argument("--min-votes", type=int, default=1)

    args = parser.parse_args()
    prompts = _parse_prompts(args.category_prompts)
    encoder = _build_encoder(args)
    db = PersonalObjectDB(
        args.db,
        dim=encoder.dim,
        require_faiss=args.vector_backend == "faiss",
    )
    if args.vector_backend == "numpy":
        db.disable_faiss()
    detector = YOLOWorldDetector(
        args.yolo_model,
        conf=args.yolo_conf,
        iou=args.yolo_iou,
        imgsz=args.yolo_imgsz,
        device=args.device,
        max_candidates=args.max_candidates,
    )
    segmenter = _build_segmenter(args)

    try:
        if args.command == "enroll":
            return enroll_camera_loop(
                args,
                prompts,
                db,
                encoder,
                detector,
                segmenter,
            )

        if args.command == "search":
            return search_camera_loop(
                args,
                prompts,
                db,
                encoder,
                detector,
                segmenter,
            )
    finally:
        db.close()
    return 1


def enroll_camera_loop(args, prompts, db, encoder, detector, segmenter) -> int:
    """Continuous enrollment session.

    Every Space press captures one frame, embeds four variants, and immediately
    appends those vectors to the same object in SQLite/FAISS.
    """

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Camera test requires OpenCV. Install it with: "
            "python -m pip install opencv-python"
        ) from exc

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    object_id: str | None = None
    capture_count = 0
    window = "A-Eye enroll - SPACE capture angle, q finish"
    print("Camera opened for continuous enrollment.")
    print("Press SPACE for each object angle. Press q when you are done.")
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                raise RuntimeError("Failed to read from camera.")
            display = frame_bgr.copy()
            cv2.putText(
                display,
                f"SPACE capture angle | q finish | saved angles: {capture_count}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Enrollment session finished.")
                if object_id is not None:
                    print(f"Object ID: {object_id}")
                    print(f"Saved angles: {capture_count}")
                    print(f"Total vectors in DB: {db.vector_count}")
                    print(f"Search backend: {'FAISS' if db.uses_faiss else 'NumPy exact'}")
                return 0
            if key != 32:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            capture_index = capture_count
            try:
                precheck_detections = detector.detect(frame_rgb, prompts)
                selected, ambiguous = select_best_detection(precheck_detections, frame_rgb.shape)
                if not args.no_save_debug:
                    debug_dir = _make_debug_dir(
                        args.debug_dir,
                        f"enroll_{capture_index + 1:02d}",
                        args.label,
                    )
                    _save_detection_debug(
                        debug_dir,
                        frame_rgb,
                        precheck_detections,
                        selected_index=_index_of_detection(precheck_detections, selected),
                        segmenter=segmenter if selected is not None else None,
                        prefix="enroll",
                    )
                    print(f"Saved debug images to: {debug_dir}")
                if selected is None:
                    print("No object detected; this capture was skipped.")
                    continue
                if ambiguous and not args.allow_ambiguous:
                    print("Ambiguous detection; this capture was skipped. Check debug images.")
                    print("Use a tighter view or pass --allow-ambiguous if this is expected.")
                    continue

                batch = build_detected_embedding_batch(
                    frame_rgb,
                    capture_index,
                    prompts,
                    encoder,
                    detector,
                    segmenter,
                    allow_ambiguous=args.allow_ambiguous,
                )
                if object_id is None:
                    obj = PersonalObject(
                        user_id=args.user_id,
                        label=args.label,
                        category=", ".join(prompts),
                    )
                    object_id = db.add_object(obj, batch.embeddings, batch.metadata)
                    print(f"Created object: {args.label}")
                    print(f"Object ID: {object_id}")
                else:
                    db.add_embeddings(object_id, batch.embeddings, batch.metadata)

                capture_count += 1
                print(
                    f"Saved angle {capture_count}: bbox={batch.selected_detection.bbox}, "
                    f"+{len(batch.embeddings)} embeddings, total_vectors={db.vector_count}"
                )
            except Exception as exc:
                print(f"Capture skipped due to error: {exc}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def search_camera_loop(args, prompts, db, encoder, detector, segmenter) -> int:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Camera test requires OpenCV. Install it with: "
            "python -m pip install opencv-python"
        ) from exc

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    search_count = 0
    window = "A-Eye search - SPACE search frame, q finish"
    print("Camera opened for continuous search.")
    print("Press SPACE to search the current frame. Press q when you are done.")
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                raise RuntimeError("Failed to read from camera.")
            display = frame_bgr.copy()
            cv2.putText(
                display,
                f"SPACE search | q finish | searches: {search_count}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Search session finished.")
                return 0
            if key != 32:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            search_count += 1
            print(f"\nSearch capture {search_count}")
            _run_search_on_frame(
                args,
                prompts,
                db,
                encoder,
                detector,
                segmenter,
                frame_rgb,
                search_count,
            )
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _run_search_on_frame(
    args,
    prompts,
    db,
    encoder,
    detector,
    segmenter,
    frame_rgb: np.ndarray,
    search_count: int,
) -> None:
    results = search_detected_objects(
        frame_rgb,
        prompts,
        db,
        encoder,
        detector,
        segmenter,
        user_id=args.user_id,
        k=args.k,
        min_similarity=args.min_similarity,
        min_valid_neighbors=args.min_valid_neighbors,
        min_votes=args.min_votes,
        max_candidates=args.max_candidates,
    )
    label = args.target_label or "any"
    if not results:
        print("No detector candidates found.")
        if not args.no_save_debug:
            debug_dir = _make_debug_dir(args.debug_dir, f"search_{search_count:02d}", label)
            _save_rgb(debug_dir / "captured_frame.jpg", frame_rgb)
            print(f"Saved captured frame to: {debug_dir}")
        return

    if not args.no_save_debug:
        debug_dir = _make_debug_dir(args.debug_dir, f"search_{search_count:02d}", label)
        _save_detection_debug(
            debug_dir,
            frame_rgb,
            [result.detection for result in results],
            selected_index=0,
            segmenter=segmenter,
            prefix="search",
        )
        print(f"Saved debug images to: {debug_dir}")

    print("Candidate results:")
    for index, result in enumerate(results, start=1):
        match_label = result.match.label or "no_match"
        print(
            f"{index}. bbox={result.detection.bbox} detector={result.detection.label} "
            f"det_score={result.detection.score:.3f} match={match_label} "
            f"found={result.match.found} confidence={result.match.confidence:.3f} "
            f"variant={result.variant_name}"
        )
    best = best_found_candidate(results, requested_label=args.target_label)
    if best is None:
        print("No confident requested-object match.")
        return
    print("Best match:")
    print(f"Found: {best.match.label}")
    print(f"Object ID: {best.match.object_id}")
    print(f"Confidence: {best.match.confidence:.3f}")
    print(f"BBox: {best.detection.bbox}")


def capture_frame(camera_index: int) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Camera test requires OpenCV. Install it with: "
            "python -m pip install opencv-python"
        ) from exc

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}.")
    window = "A-Eye camera test - SPACE capture, q quit"
    print("Camera opened. Hold the object in view, press SPACE to capture, or q to quit.")
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                raise RuntimeError("Failed to read from camera.")
            display = frame_bgr.copy()
            cv2.putText(
                display,
                "SPACE capture | q quit",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                raise SystemExit(1)
            if key == 32:
                return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _build_encoder(args):
    if args.encoder == "openclip":
        return build_encoder(
            "openclip",
            model_name=args.openclip_model,
            pretrained=args.openclip_pretrained,
            device=args.device,
            precision=args.precision,
        )
    return build_encoder("histogram")


def _build_segmenter(args):
    if args.segmenter == "box":
        return BoxSegmenter()
    if not args.sam_checkpoint:
        raise ValueError("--sam-checkpoint is required when --segmenter sam is used.")
    return SAMBoxSegmenter(
        Path(args.sam_checkpoint),
        model_type=args.sam_model_type,
        device=args.device or "cpu",
    )


def _parse_prompts(raw: str) -> list[str]:
    prompts = [part.strip() for part in raw.split(",") if part.strip()]
    if not prompts:
        raise ValueError("At least one category prompt is required.")
    return prompts


def _make_debug_dir(root: str | Path, mode: str, label: str) -> Path:
    from datetime import datetime
    import re

    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") or "object"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(root) / f"{stamp}_{mode}_{safe_label}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_detection_debug(
    output_dir: Path,
    frame_rgb: np.ndarray,
    detections,
    *,
    selected_index: int | None,
    segmenter,
    prefix: str,
) -> None:
    _save_rgb(output_dir / f"{prefix}_captured_frame.jpg", frame_rgb)
    _save_overlay(output_dir / f"{prefix}_bbox_overlay.jpg", frame_rgb, detections, selected_index)
    for index, detection in enumerate(detections, start=1):
        candidate_prefix = f"{prefix}_candidate_{index:02d}"
        _save_rgb(output_dir / f"{candidate_prefix}_crop.jpg", crop_image(frame_rgb, detection.bbox))
        if segmenter is None:
            continue
        mask = segmenter.segment(frame_rgb, detection.bbox)
        _save_mask(output_dir / f"{candidate_prefix}_mask.png", mask)
        variants = generate_variants(frame_rgb, mask, detection.bbox)
        for variant in variants:
            _save_rgb(output_dir / f"{candidate_prefix}_{variant.name}.jpg", variant.image)


def _save_overlay(path: Path, frame_rgb: np.ndarray, detections, selected_index: int | None) -> None:
    try:
        import cv2
    except ImportError:
        _save_rgb(path, frame_rgb)
        return
    image = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    for index, detection in enumerate(detections):
        x1, y1, x2, y2 = detection.bbox
        selected = selected_index is not None and index == selected_index
        color = (0, 255, 0) if selected else (0, 165, 255)
        thickness = 3 if selected else 2
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        text = f"{index + 1}:{detection.label} {detection.score:.2f}"
        cv2.putText(
            image,
            text,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), image)


def _save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Saving debug images requires opencv-python.") from exc
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def _save_mask(path: Path, mask: np.ndarray) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Saving debug masks requires opencv-python.") from exc
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))


def _index_of_detection(detections, selected) -> int | None:
    if selected is None:
        return None
    for index, detection in enumerate(detections):
        if detection == selected:
            return index
    return None


if __name__ == "__main__":
    raise SystemExit(main())
