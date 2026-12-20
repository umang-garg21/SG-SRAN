"""Command-line entry point for SG-SRAN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sgsran_service.core import run_super_resolution_from_file


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sgsran-ebsd",
        description="4x4 super-resolution for numerical FCC/HCP quaternion EBSD maps.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    infer = commands.add_parser("infer", help="Run one local inference job")
    infer.add_argument("--input", required=True, type=Path, help="Input .npy or .npz quaternion map")
    infer.add_argument("--material", required=True, choices=("FCC", "HCP", "fcc", "hcp"))
    infer.add_argument("--checkpoint", type=Path, help="External .pt/.pth checkpoint path")
    infer.add_argument("--output-dir", required=True, type=Path)
    infer.add_argument("--quaternion-order", choices=("wxyz", "xyzw"), default="wxyz")
    infer.add_argument(
        "--input-mode",
        choices=("AUTO", "IMAGE", "BATCH", "VOLUME", "auto", "image", "batch", "volume"),
        default="AUTO",
        help="Rank-4 data must be identified as BATCH or VOLUME",
    )
    infer.add_argument(
        "--upsampling-plane",
        choices=("XY", "XZ", "YZ", "xy", "xz", "yz"),
        default="XY",
        help="Plane to upsample for VOLUME input; IMAGE/BATCH use XY",
    )
    infer.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:<index>")
    infer.add_argument("--ref-dir", choices=("X", "Y", "Z", "ALL"), default="ALL")
    infer.add_argument("--overwrite", action="store_true")

    serve = commands.add_parser("serve", help="Run the HTTP API")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--log-level", default="info")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "infer":
        artifacts = run_super_resolution_from_file(
            args.input,
            args.material,
            args.checkpoint,
            args.output_dir,
            quaternion_order=args.quaternion_order,
            input_mode=args.input_mode,
            upsampling_plane=args.upsampling_plane,
            device=args.device,
            ref_dir=args.ref_dir,
            overwrite=args.overwrite,
        )
        print(json.dumps(artifacts.as_dict(), indent=2))
        return

    import uvicorn

    # One worker is deliberate: the process owns and reuses one GPU model/cache.
    uvicorn.run(
        "sgsran_service.api:app",
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        workers=1,
    )


if __name__ == "__main__":
    main()

