"""Opt-in long-lived inference worker for local app tracking and live camera.

Started only by src/local_app/worker_client.py (never by a browser). Protocol:
one JSON line per request on stdin, one JSON line per response on stdout, strictly
sequential (no queue, no threads). Models load lazily on the first request that
needs them and are reused until the process exits (stdin EOF, idle shutdown by
the server, or a failure). Requests may reference only a direct child of
<output-root>/uploads. Legacy results go to a fresh <output-root>/live_photo_*
directory; live requests return a compact frame and delete their scratch files.
Raw exceptions/paths are never written to stdout: failures carry a public code.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROTOCOL = 'e11-worker-v1'
REQUEST_ID = re.compile(r'[0-9a-f]{24}')
UPLOAD_NAME = re.compile(r'[0-9a-f]{24}\.(?:jpg|png)')
REQUEST_KEYS = {'id', 'image', 'profile'}


def checked_upload(output_root: Path, value) -> Path:
    if not isinstance(value, str):
        raise ValueError('bad path')
    path = Path(value).resolve()
    uploads = (output_root / 'uploads').resolve()
    if path.parent != uploads or not UPLOAD_NAME.fullmatch(path.name) or not path.is_file():
        raise ValueError('untrusted path')
    return path


def emit(stream, value: dict) -> None:
    stream.write(json.dumps(value, ensure_ascii=True, allow_nan=False) + '\n')
    stream.flush()


def serve(cache, output_root: Path, lines, out, analyze=None, *, live_scratch_root: Path | None = None) -> int:
    """Sequential request loop; returns the number of handled requests."""
    from src.local_app.errors import LocalFailure, classify_failure
    from src.local_app.profiles import PROFILES
    if analyze is None:
        from src.local_app.inference_engine import analyze_frame as analyze
    handled = 0
    emit(out, {'protocol': PROTOCOL, 'ready': True})
    for line in lines:
        handled += 1
        try:
            request = json.loads(line)
            rid = request.get('id') if isinstance(request, dict) else None
        except ValueError:
            request, rid = None, None
        live = isinstance(request, dict) and request.get('live') is True
        if (not isinstance(request, dict) or set(request) != (REQUEST_KEYS | {'live'} if live else REQUEST_KEYS)
                or not isinstance(rid, str) or not REQUEST_ID.fullmatch(rid)
                or not isinstance(request.get('profile'), str) or request['profile'] not in PROFILES
                or (getattr(cache, 'device', None) == 'cuda' and not live)):
            emit(out, {'id': rid if isinstance(rid, str) and REQUEST_ID.fullmatch(rid) else None,
                       'ok': False, 'code': 'INPUT_INVALID'})
            continue
        try:
            image = checked_upload(output_root, request['image'])
        except (ValueError, OSError):
            emit(out, {'id': rid, 'ok': False, 'code': 'INPUT_INVALID'})
            continue
        try:
            if live:
                with TemporaryDirectory(prefix='.camera-frame-', dir=live_scratch_root or output_root) as scratch:
                    result = analyze(cache, image, Path(scratch), request['profile'], live=True)
                key = 'frame'
            else:
                result = analyze(cache, image, output_root, request['profile'])
                key = 'html'
            emit(out, {'id': rid, 'ok': True, key: result[key], 'timing': result['timing']})
        except LocalFailure as exc:
            emit(out, {'id': rid, 'ok': False, 'code': exc.code})
        except MemoryError:
            emit(out, {'id': rid, 'ok': False, 'code': 'HOST_MEMORY_EXHAUSTED'})
        except Exception as exc:  # public code only; raw text may contain private paths
            emit(out, {'id': rid, 'ok': False,
                       'code': classify_failure(type(exc).__name__ + ': ' + str(exc)[:2048])})
    return handled


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--dinov2-repo', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--live-scratch-root', type=Path)
    p.add_argument('--rfdetr-checkpoint', type=Path)
    p.add_argument('--rfdetr-sha256')
    p.add_argument('--marica-dir', type=Path)
    p.add_argument('--dinov2-checkpoint', type=Path)
    p.add_argument('--experimental-subtype-manifest', type=Path,
                   help='C08 DINOv2 subtype ensemble manifest for live frames (opt-in)')
    args = p.parse_args()
    out = sys.stdout
    # Library chatter (warnings, progress) must never corrupt the JSON protocol.
    sys.stdout = sys.stderr
    from scripts.analyze_new_photo import MARICA_DIR, RFDETR_WEIGHTS
    from scripts.check_dinov2_handoff import DEFAULT_MAPPING, DEFAULT_WEIGHTS
    from src.local_app.errors import LocalFailure
    from src.local_app.inference_engine import ModelCache
    output_root = args.output_root.resolve()
    try:
        live_scratch_root = args.live_scratch_root
        if live_scratch_root is not None:
            live_scratch_root = live_scratch_root.resolve()
            if live_scratch_root.parent != output_root or not live_scratch_root.is_dir():
                raise LocalFailure('STORAGE_UNAVAILABLE')
        cache = ModelCache(device=args.device, dinov2_source=args.dinov2_repo,
                           rfdetr_checkpoint=args.rfdetr_checkpoint or RFDETR_WEIGHTS,
                           marica_dir=args.marica_dir or MARICA_DIR,
                           dinov2_checkpoint=args.dinov2_checkpoint or DEFAULT_WEIGHTS,
                           mapping=DEFAULT_MAPPING, rfdetr_sha256=args.rfdetr_sha256,
                           subtype_manifest=args.experimental_subtype_manifest)
    except LocalFailure as exc:
        emit(out, {'protocol': PROTOCOL, 'ready': False, 'code': exc.code})
        raise SystemExit(3)
    except Exception:
        emit(out, {'protocol': PROTOCOL, 'ready': False, 'code': 'CHECKPOINT_MISSING'})
        raise SystemExit(3)
    serve(cache, output_root, sys.stdin, out, live_scratch_root=live_scratch_root)


if __name__ == '__main__':
    main()
