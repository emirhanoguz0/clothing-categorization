"""E13 fixed public diagnostics. Raw subprocess output is never a public message."""
from pathlib import Path

from .upload import InputError

CATALOG = {
    'CHECKPOINT_MISSING': ('A required model weights file or handoff record is missing.',
        'Check the local files and verified handoff records for the three models listed in the setup guide. Nothing is downloaded automatically.'),
    'DINO_SOURCE_UNAVAILABLE': ('No trusted local DINOv2 source folder is available.',
        'Check hubconf.py and the dinov2 folder in the local source copy you trust; select it explicitly with --dinov2-repo. Do not use a linked folder.'),
    'CUDA_UNAVAILABLE': ('The requested CUDA device is not available in this Python environment.',
        'Check the correct Python environment, the NVIDIA driver and a CUDA-compatible Torch install. If you want CPU, restart explicitly with --device cpu.'),
    'DEVICE_UNSUPPORTED': ('The model operation is not compatible with the selected CPU/CUDA device.',
        'Check that the model dependencies support the device you selected. The device is never switched silently; retry by explicitly choosing another device.'),
    'GPU_MEMORY_EXHAUSTED': ('GPU memory ran out during analysis.',
        'Close other GPU applications and retry with a single photo. There is no guarantee it fits on an RTX 3060 Laptop 6 GB; choosing CPU requires --device cpu explicitly.'),
    'HOST_MEMORY_EXHAUSTED': ('System memory ran out during analysis.',
        'Close other applications and retry with a smaller photo. Choosing CPU does not remove the RAM requirement.'),
    'DEPENDENCY_UNAVAILABLE': ('A required Python or model dependency was not found.',
        'Start the server from the Python environment you prepared for the project. Check the package and version compatibility in the setup guide.'),
    'PHOTO_SIZE_INVALID': ('The photo is empty or exceeds the 30 MiB limit.', 'Select a local JPEG/PNG between 1 byte and 30 MiB.'),
    'PHOTO_FORMAT_INVALID': ('A supported JPEG/PNG photo format could not be verified.', 'Instead of changing the file extension, re-export the photo as a real JPEG or PNG.'),
    'PHOTO_DECODE_FAILED': ('The photo could not be decoded safely.', 'Re-save the corrupt or truncated file; try a different JPEG/PNG.'),
    'PHOTO_DIMENSIONS_INVALID': ('The photo dimensions exceed the 35 megapixel limit.', 'Reduce the photo pixel dimensions and retry.'),
    'ANALYSIS_BUSY': ('Another photo is being analyzed.', 'Wait until the current job finishes; a second analysis was not started.'),
    'STORAGE_UNAVAILABLE': ('The photo or analysis output could not be written to local disk.', 'Check write permission and free disk space for the output folder; keep outputs out of Git.'),
    'ANALYSIS_START_FAILED': ('The analysis process could not be started.', 'Check the Python environment and local sources, then retry. Restart the server if it does not respond.'),
    'MODEL_FAILED': ('The model process failed; no analysis result was produced.', 'Check setup, weights and device compatibility; you can share the error code. Do not share private photos or session information.'),
    'RESULT_MISSING': ('The analysis process did not report a result HTML record.', 'Check that the local output folder is writable and the model process completed, then retry.'),
    'RESULT_INVALID': ('The reported result file is invalid or cannot be found.', 'Re-run the analysis without moving the output by hand; an old result was not selected automatically.'),
    'LOCAL_ACCESS_REQUIRED': ('This server is only reachable from the local 127.0.0.1 address.', 'Open the 127.0.0.1 address shown in the server terminal on the same computer.'),
    'SESSION_INVALID': ('The local session could not be verified.', 'Reopen the server home page; refresh the old tab. Do not share the session key.'),
    'ORIGIN_INVALID': ('The request does not come from this local application page.', 'Submit the photo only from the server\'s own 127.0.0.1 page.'),
    'UPLOAD_INCOMPLETE': ('The photo transfer could not be completed.', 'Check the local connection and select the photo again.'),
    'JOB_NOT_FOUND': ('This analysis record was not found.', 'The server may have been restarted; start the analysis again from the home page.'),
    'REPORT_UNAVAILABLE': ('The requested result file cannot be accessed.', 'Use only the result link produced for this analysis; private files are not served.'),
    'NOT_FOUND': ('The requested local page was not found.', 'Return to the application home page.'),
    'INPUT_INVALID': ('The request could not be verified.', 'Retry by selecting a valid photo from the local home page.'),
    'LOCAL_SERVER_UNAVAILABLE': ('The local server could not be started.', 'Check that the selected port is free and local listening is allowed; do not expose the server to an external network.'),
    'TRACK_LIMIT_REACHED': ('The frame limit for this experimental tracking was reached.',
        'Stop and restart tracking; at most 10 frames are analyzed in sequence per tracking session.'),
    'TRACK_INVALID': ('The experimental tracking request could not be verified.',
        'Refresh the page and restart tracking. Tracking is enabled only with --experimental-webcam.'),
    'TRACK_OBSERVATION_UNAVAILABLE': ('The tracking observation for this frame could not be read.',
        'The frame\'s analysis result may be on a separate link; tracking continued without matching this frame.'),
    'WORKER_FAILED': ('The experimental persistent model process (E11) did not respond or closed; this frame was not analyzed.',
        'Restart tracking; the model process is reopened for the next frame. Photo analysis is not affected.'),
    'PROFILE_INVALID': ('The experimental tracking profile could not be verified.',
        'Refresh the page and select one of the Fast, Balanced or Detailed profiles. The profile is enabled only with --experimental-persistent-worker.'),
    'LIVE_FRAME_INVALID': ('The synthetic video frame exceeds the size or format limit.',
        'Refresh the page and restart the synthetic stream. Frames can be at most 960 px and a 2 MiB JPEG.'),
    'LIVE_DINO_CHECKPOINT_MISSING': ('The DINOv2 EXP-003C weights for the Detailed profile are missing.',
        'Prepare the original, SHA-256-verified EXP-003C checkpoint or select the Fast or Balanced profile.'),
    'DINO_CHECKPOINT_INVALID': ('The DINOv2 EXP-003C checkpoint identity could not be verified.',
        'Compare the file with the producer record and the expected SHA-256.'),
    'INTERNAL_ERROR': ('The operation could not be completed safely.', 'Check the local setup and disk permissions and retry; private technical details were not included in the response.'),
}


def error_info(code):
    key = code if isinstance(code, str) and code in CATALOG else 'INTERNAL_ERROR'
    message, action = CATALOG[key]
    return dict(code=key, message=message, action=action)


class LocalFailure(InputError):
    def __init__(self, code):
        info = error_info(code)
        super().__init__(info['message'], code=info['code'])


def classify_failure(text):
    """Best-effort category from a failed child, not proof of installed hardware."""
    text = text.lower()
    if ('out of memory' in text and ('cuda' in text or 'gpu' in text)):
        return 'GPU_MEMORY_EXHAUSTED'
    if any(s in text for s in ('memoryerror', 'not enough memory', 'defaultcpuallocator', 'cannot allocate memory')):
        return 'HOST_MEMORY_EXHAUSTED'
    if any(s in text for s in ('local dinov2 source not found', 'trusted local dinov2 repository')):
        return 'DINO_SOURCE_UNAVAILABLE'
    if any(s in text for s in ('checkpoint missing', 'missing checkpoint', 'checkpoint not found',
                               'best.pt missing:', 'file missing:', 'no such file or directory')) and any(
            s in text for s in ('checkpoint', '.pth', '.pt', 'thresholds.json', 'metadata.json', 'calibration_config.json')):
        return 'CHECKPOINT_MISSING'
    if any(s in text for s in ('cuda requested but not available', 'cuda is unavailable', 'cuda is not available',
                               'not compiled with cuda', 'no nvidia driver', 'cuda driver version is insufficient')):
        return 'CUDA_UNAVAILABLE'
    if any(s in text for s in ('not implemented for cpu', 'same device', 'expected device', 'not implemented for cuda')):
        return 'DEVICE_UNSUPPORTED'
    if any(s in text for s in ('modulenotfounderror', 'importerror', 'dll load failed', 'operator torchvision::')):
        return 'DEPENDENCY_UNAVAILABLE'
    return 'MODEL_FAILED'


def validate_local_source(source):
    """Inspect layout/links only; never import or certify user-supplied source code."""
    source = Path(source).expanduser().absolute()
    try:
        for target in (source/'hubconf.py', source/'dinov2'):
            for part in (target, *target.parents):
                if part.is_symlink() or (hasattr(part, 'is_junction') and part.is_junction()):
                    raise LocalFailure('DINO_SOURCE_UNAVAILABLE')
        if not (source/'hubconf.py').is_file() or not (source/'dinov2').is_dir():
            raise LocalFailure('DINO_SOURCE_UNAVAILABLE')
        return source.resolve()
    except OSError as exc:
        raise LocalFailure('DINO_SOURCE_UNAVAILABLE') from exc
