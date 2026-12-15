r"""EXP-018: private loopback web uploader and new-photo runner.

Runs only on 127.0.0.1 (no Internet/server upload), no web frameworks or installs.
Requires the same environment and model checkpoints as EXP-017.

Windows:
  .\.venv-rfdetr\Scripts\python.exe scripts\local_app.py --dinov2-repo "$env:LOCALAPPDATA\dinov2_source"
Open the printed http://127.0.0.1:8765 address and enter the printed local
session code. Stop with Ctrl+C; a restart requires a new session.

Upload a local JPG/PNG in the browser. Python invokes the tested EXP-017 pipeline
in a child process; per-run output stays under ignored outputs/new_photo_analysis.
No weights are modified, retrained, or checked into Git.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Compatibility exports for existing EXP-018 callers; the CLI stays here.
from src.local_app.http_server import authorized_host, create_server
from src.local_app.results import ALLOWED_STATIC, MIME, RUN_ID_PATTERN, safe_result_path
from src.local_app.studio import LocalStudio
from src.local_app.upload import InputError, MAX_PHOTO_BYTES, MAX_PIXELS, validate_image_bytes
from src.local_app.view import launcher_html
from src.local_app.errors import validate_local_source, error_info


def _console_safe_streams() -> None:
    """Never crash on Turkish console text (CI-01).

    Redirected Windows output uses the locale code page (e.g. cp1252), which
    cannot encode non-ASCII letters. Keep the stream's encoding and escape only what it
    cannot represent; UTF-8 consoles print the text unchanged.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            "çğıöşüÇĞİÖŞÜ".encode(stream.encoding or "ascii")
        except (UnicodeEncodeError, LookupError):
            try:
                reconfigure(errors="backslashreplace")
            except (ValueError, OSError):
                pass


def main() -> None:
    _console_safe_streams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline", choices=('three-model', 'yolo'), default='three-model')
    p.add_argument("--dinov2-repo", type=Path)
    p.add_argument("--checkpoint", type=Path, help='YOLO only: existing trusted 8-class checkpoint')
    p.add_argument("--checkpoint-sha256", help='YOLO only: expected checkpoint SHA256')
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs/new_photo_analysis")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--rfdetr-checkpoint", type=Path, help="Three-model: existing local RF-DETR checkpoint")
    p.add_argument("--rfdetr-sha256", help="Three-model: independently expected RF-DETR checkpoint SHA256")
    p.add_argument("--marica-dir", type=Path, help="Three-model: existing verified EfficientNet handoff directory")
    p.add_argument("--dinov2-checkpoint", type=Path, help="Three-model: existing pinned DINOv2 checkpoint")
    p.add_argument("--experimental-person-crops", action="store_true",
                   help="PHOTO-STABLE #110 experimental multi-person crops (three-model only; default off)")
    p.add_argument("--experimental-subtype-checkpoint", type=Path,
                   help="E16 opt-in EXPERIMENTAL (three-model only): existing local v10b EfficientNet-B0 "
                        "subtype checkpoint; default off")
    p.add_argument("--experimental-subtype-manifest", type=Path,
                   help="C08 opt-in EXPERIMENTAL (three-model only): DINOv2 ensemble manifest, e.g. "
                        "configs/c08_dinov2_ensemble_v1.json; default off")
    p.add_argument("--experimental-t4-head", type=Path,
                   help="TBT2 T4 opt-in EXPERIMENTAL (three-model only): .npz decoder-embedding subtype head; "
                        "metadata only, default off")
    p.add_argument("--experimental-webcam", action="store_true",
                   help="E09 EXPERIMENTAL local webcam prototype: explicit open/close and single-still "
                        "capture; real camera is gated by PHOTO-STABLE #110")
    live_mode = p.add_mutually_exclusive_group()
    live_mode.add_argument("--physical-webcam", action="store_true",
                           help="Enable a local browser camera source. Camera stays off until opened in the app.")
    live_mode.add_argument("--synthetic-live", action="store_true",
                   help="Continuous live analysis of generated browser video only; camera hardware stays off")
    p.add_argument("--experimental-persistent-worker", action="store_true",
                   help="E11 EXPERIMENTAL (requires --experimental-webcam, CPU, three-model; default off): "
                        "E10 tracking frames reuse models in one long-lived local worker process and can "
                        "use Fast/Balanced/Detailed profiles. Photo uploads keep the one-shot process")
    p.add_argument("--require-session-code", action="store_true",
                   help="Ask for the one-time session code printed here before the UI opens (default: open directly)")
    p.add_argument("--worker-idle-seconds", type=float, default=300.,
                   help="E11: stop the persistent worker (and free its models) after this many idle seconds")
    args = p.parse_args()
    try:
        if args.experimental_webcam:
            p.error('The real camera is waiting for PHOTO-STABLE #110 approval. Use --synthetic-live for the synthetic stream.')
        if args.pipeline == 'three-model' and args.dinov2_repo is None and not args.synthetic_live:
            p.error('--dinov2-repo is required for the three-model pipeline')
        source = args.dinov2_repo or ROOT
        if args.pipeline == 'three-model' and not args.synthetic_live:
            source = validate_local_source(source)
        studio = LocalStudio(args.output_root, source, args.device, pipeline=args.pipeline,
                             checkpoint=args.checkpoint, checkpoint_sha256=args.checkpoint_sha256,
                             rfdetr_checkpoint=args.rfdetr_checkpoint, marica_dir=args.marica_dir,
                             dinov2_checkpoint=args.dinov2_checkpoint, rfdetr_sha256=args.rfdetr_sha256,
                             experimental_person_crops=args.experimental_person_crops,
                             experimental_webcam=args.experimental_webcam,
                             synthetic_live=args.synthetic_live,
                             physical_webcam=args.physical_webcam,
                             worker_idle_seconds=args.worker_idle_seconds,
                             experimental_persistent_worker=args.experimental_persistent_worker,
                             **({'experimental_subtype_checkpoint': args.experimental_subtype_checkpoint}
                                if args.experimental_subtype_checkpoint is not None else {}),
                             **({'experimental_subtype_manifest': args.experimental_subtype_manifest}
                                if args.experimental_subtype_manifest is not None else {}),
                             **({'experimental_t4_head': args.experimental_t4_head}
                                if args.experimental_t4_head is not None else {}))
        server = create_server(studio, args.port, require_code=args.require_session_code)
    except (InputError, OSError, ValueError) as exc:
        info = error_info(exc.code if isinstance(exc, InputError) else 'LOCAL_SERVER_UNAVAILABLE')
        p.error(f"[{info['code']}] {info['message']} {info['action']}")
    print("=== local app server ready ===", flush=True)
    print(f"URL: http://127.0.0.1:{args.port}", flush=True)
    if args.require_session_code:
        print(f"Sign-in code (do not share): {server.bootstrap_code}", flush=True)
    print("Only loopback clients accepted. Ctrl+C stops the server.", flush=True)
    if args.experimental_person_crops:
        print('EXPERIMENTAL person-focused crop on: for multi-person photos; off by default.', flush=True)
    if args.experimental_subtype_checkpoint is not None:
        print('EXPERIMENTAL subtype (E16) on: v10b EfficientNet-B0 + B06; not an OOD verification.', flush=True)
    if args.experimental_subtype_manifest is not None:
        print('EXPERIMENTAL subtype (C08) on: DINOv2 ensemble + C07 calibration; OOD verification is limited.', flush=True)
    if args.experimental_t4_head is not None:
        print('EXPERIMENTAL T4 subtype on: RF8 embedding head, metadata only; awaiting human acceptance.', flush=True)
    if args.physical_webcam:
        print(f'Local camera mode enabled · {args.device.upper()} · open the camera from the browser.', flush=True)
    if args.synthetic_live:
        print(f'Synthetic live stream on · {args.device.upper()} · real camera off (PHOTO-STABLE #110).', flush=True)
    if args.experimental_persistent_worker:
        print('EXPERIMENTAL persistent model process (E11) on: tracking frames only; models load on the first frame, '
              f'and it closes after {args.worker_idle_seconds:.0f} s idle.', flush=True)
    if args.device == 'cpu':
        print('CPU explicitly selected; analysis can be slow and needs RAM. No automatic CUDA switch.', flush=True)
    try:
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        print("\nStopped the local app.")
    finally:
        server.server_close()
        studio.shutdown()


if __name__ == "__main__":
    main()
