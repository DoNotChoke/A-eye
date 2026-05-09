from __future__ import annotations

import argparse
from pathlib import Path

from packages.core.embeddings import build_encoder
from packages.core.image_io import load_image
from packages.core.vector_db import PersonalObjectDB
from packages.enrollment.pipeline import enroll_object
from packages.inference.matcher import match_embedding, summarize_results


def main() -> int:
    parser = argparse.ArgumentParser(prog="aeye", description="A-Eye Milestone 1 CLI")
    parser.add_argument("--db", default="data/aeye_db", help="Vector DB directory")
    parser.add_argument(
        "--encoder",
        default="histogram",
        choices=["histogram", "openclip"],
        help="Embedding encoder. Use histogram for no-download demos.",
    )
    parser.add_argument(
        "--vector-backend",
        default="auto",
        choices=["auto", "faiss", "numpy"],
        help="Vector search backend. Use faiss to require FAISS and fail if unavailable.",
    )
    parser.add_argument("--openclip-model", default="ViT-B-16-SigLIP")
    parser.add_argument("--openclip-pretrained", default="webli")
    parser.add_argument("--device", default=None, help="Torch device for OpenCLIP, e.g. cpu or cuda")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "amp"])
    subparsers = parser.add_subparsers(dest="command", required=True)

    enroll = subparsers.add_parser("enroll", help="Enroll one object from images")
    enroll.add_argument("--label", required=True)
    enroll.add_argument("--user-id", default="default")
    enroll.add_argument("--category", default="")
    enroll.add_argument("--alias", action="append", default=[])
    enroll.add_argument("--image", action="append", required=True, dest="images")

    search = subparsers.add_parser("search", help="Search for one image/crop")
    search.add_argument("--image", required=True)
    search.add_argument("--user-id", default="default")
    search.add_argument("--k", type=int, default=5)
    search.add_argument("--min-similarity", type=float, default=0.75)
    search.add_argument("--min-valid-neighbors", type=int, default=3)
    search.add_argument("--min-votes", type=int, default=3)

    subparsers.add_parser("list", help="List enrolled objects")

    args = parser.parse_args()
    encoder_kwargs = {}
    if args.encoder == "openclip":
        encoder_kwargs = {
            "model_name": args.openclip_model,
            "pretrained": args.openclip_pretrained,
            "device": args.device,
            "precision": args.precision,
        }
    encoder = build_encoder(args.encoder, **encoder_kwargs)
    db = PersonalObjectDB(
        args.db,
        dim=encoder.dim,
        require_faiss=args.vector_backend == "faiss",
    )
    if args.vector_backend == "numpy":
        db.disable_faiss()
    try:
        if args.command == "enroll":
            object_id = enroll_object(
                [Path(path) for path in args.images],
                args.label,
                db,
                encoder,
                user_id=args.user_id,
                aliases=args.alias,
                category=args.category,
            )
            print(f"Enrolled: {args.label}")
            print(f"Object ID: {object_id}")
            print(f"Reference images: {len(args.images)}")
            print(f"Total vectors in DB: {db.vector_count}")
            print(f"Search backend: {'FAISS' if db.uses_faiss else 'NumPy exact'}")
            return 0

        if args.command == "search":
            image = load_image(args.image)
            embedding = encoder.encode_image(image)
            result = match_embedding(
                embedding,
                db,
                user_id=args.user_id,
                k=args.k,
                min_similarity=args.min_similarity,
                min_valid_neighbors=args.min_valid_neighbors,
                min_votes=args.min_votes,
            )
            if result.found:
                print(f"Found: {result.label}")
                print(f"Object ID: {result.object_id}")
                print(f"Confidence: {result.confidence:.3f}")
                print(f"Votes: {result.votes}/{result.total_neighbors}")
            else:
                print("No confident match.")
                print(f"Reason: {result.reason}")
                print(f"Best score: {result.confidence:.3f}")
            print("Top matches:")
            for label, votes, avg_score in summarize_results(result.top_results):
                print(f"- {label}: {votes}/{len(result.top_results)} votes, avg_sim={avg_score:.3f}")
            return 0

        if args.command == "list":
            objects = db.list_objects()
            print(f"Search backend: {'FAISS' if db.uses_faiss else 'NumPy exact'}")
            if not objects:
                print("No objects enrolled.")
                return 0
            for obj in objects:
                print(f"{obj.label} ({obj.object_id}) refs={len(obj.reference_images)}")
            return 0
    finally:
        db.close()
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
