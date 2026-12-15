"""EXP-018 single-job upload storage, subprocess lifecycle and bounded status log."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import secrets
import subprocess
from tempfile import TemporaryDirectory
import threading
import time

from .model_invocation import ROOT, analysis_command
from .results import RUN_ID_PATTERN
from .upload import InputError, validate_image_bytes
from .errors import LocalFailure, error_info, classify_failure


class LocalStudio:
    def __init__(self, output_root: Path, dinov2_source: Path, device: str = "cuda", *,
                 pipeline: str = 'three-model', checkpoint: Path | None = None,
                 checkpoint_sha256: str | None = None,
                 rfdetr_checkpoint: Path | None = None,
                 marica_dir: Path | None = None,
                 dinov2_checkpoint: Path | None = None,
                 rfdetr_sha256: str | None = None,
                 experimental_subtype_checkpoint: Path | None = None,
                 experimental_subtype_manifest: Path | None = None,
                 experimental_person_crops: bool = False,
                 experimental_t4_head: Path | None = None,
                 experimental_webcam: bool = False,
                 experimental_persistent_worker: bool = False,
                 synthetic_live: bool = False,
                 physical_webcam: bool = False,
                 worker_idle_seconds: float = 300.):
        if device not in ('cpu', 'cuda'):
            raise LocalFailure('DEVICE_UNSUPPORTED')
        self.root = output_root.resolve()
        self.dinov2_source = dinov2_source.resolve()
        self.device = device
        if pipeline not in ('three-model', 'yolo'):
            raise ValueError('Unsupported photo pipeline')
        if pipeline == 'yolo':
            from scripts.photo_segment import checked_checkpoint
            if checkpoint is None or checkpoint_sha256 is None:
                raise ValueError('YOLO requires an explicit checkpoint and SHA256')
            checkpoint = checkpoint.expanduser().resolve()
            checked_checkpoint(checkpoint, checkpoint_sha256)
        self.pipeline = pipeline
        self.checkpoint = checkpoint
        self.checkpoint_sha256 = checkpoint_sha256
        self.model_paths = {key: path.expanduser().resolve() for key, path in (
            ('rfdetr_checkpoint', rfdetr_checkpoint), ('marica_dir', marica_dir),
            ('dinov2_checkpoint', dinov2_checkpoint)) if path is not None}
        if rfdetr_sha256 is not None:
            self.model_paths['rfdetr_sha256'] = rfdetr_sha256
        if experimental_subtype_checkpoint is not None:
            if pipeline != 'three-model':
                raise ValueError('Experimental subtype requires the three-model pipeline')
            self.model_paths['experimental_subtype_checkpoint'] = experimental_subtype_checkpoint.expanduser().resolve()
        if experimental_subtype_manifest is not None:
            if pipeline != 'three-model' or experimental_subtype_checkpoint is not None:
                raise ValueError('Experimental subtype manifest requires the three-model pipeline and no checkpoint')
            self.model_paths['experimental_subtype_manifest'] = experimental_subtype_manifest.expanduser().resolve()
        self.experimental_subtype = experimental_subtype_checkpoint is not None or experimental_subtype_manifest is not None
        if experimental_person_crops:
            if pipeline != 'three-model':
                raise ValueError('Experimental person crops requires the three-model pipeline')
            self.model_paths['experimental_person_crops'] = True
        self.experimental_person_crops = experimental_person_crops
        if experimental_t4_head is not None:
            if pipeline != 'three-model':
                raise ValueError('Experimental T4 head requires the three-model pipeline')
            self.model_paths['experimental_t4_head'] = experimental_t4_head.expanduser().resolve()
        self.experimental_t4_head = experimental_t4_head is not None
        # E09 UI-only opt-in: captured stills use the same start()/validation path.
        self.experimental_webcam = bool(experimental_webcam)
        self.synthetic_live = bool(synthetic_live)
        self.physical_webcam = bool(physical_webcam)
        self.continuous_live = self.synthetic_live or self.physical_webcam
        if self.continuous_live and (self.experimental_webcam or pipeline != 'three-model'):
            raise ValueError('Continuous live requires the three-model pipeline')
        if self.synthetic_live and self.physical_webcam:
            raise ValueError('Physical webcam mode already includes a synthetic source')
        # E11 opt-in: one long-lived CPU worker reuses loaded models for E10 tracking
        # frames only. Photo uploads and E09 single stills keep the one-shot process.
        self.worker = None
        self.live_temp = None
        if experimental_persistent_worker or self.continuous_live:
            if not (self.experimental_webcam or self.continuous_live) or pipeline != 'three-model':
                raise ValueError('Persistent worker requires --experimental-webcam and the three-model pipeline')
            if not self.continuous_live and device != 'cpu':
                raise ValueError('Persistent worker is CPU-only; GPU residency is NOT_RUN')
            if experimental_subtype_checkpoint is not None or experimental_person_crops or experimental_t4_head is not None:
                raise ValueError('Persistent worker does not support E16 subtype, T4 head or person crops')
            from .worker_client import PersistentWorker, worker_command
            if self.physical_webcam:
                self.live_temp = TemporaryDirectory(prefix='local-app-live-')
            worker_root = Path(self.live_temp.name) if self.live_temp else self.root
            command = worker_command(
                worker_root, self.dinov2_source, rfdetr_checkpoint=self.model_paths.get('rfdetr_checkpoint'),
                marica_dir=self.model_paths.get('marica_dir'),
                dinov2_checkpoint=self.model_paths.get('dinov2_checkpoint'),
                rfdetr_sha256=self.model_paths.get('rfdetr_sha256'), device=device,
                subtype_manifest=self.model_paths.get('experimental_subtype_manifest') if self.continuous_live else None)
            live_limits = ({'live_scratch_root': worker_root, 'ready_timeout': 60., 'frame_timeout': 180.}
                           if self.continuous_live else {})
            self.worker = PersistentWorker(command, idle_seconds=worker_idle_seconds, **live_limits)
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.live_job: str | None = None
        self.unremoved_live_upload: Path | None = None
        self.live_done: threading.Event | None = None
        self.closed = False
        self.busy = False

    @property
    def persistent_worker(self) -> bool:
        return self.worker is not None

    def live_profiles(self) -> dict[str, str | None]:
        """Report missing setup files without importing or loading any model."""
        output = ROOT / 'outputs'
        detector = self.model_paths.get('rfdetr_checkpoint', output / 'rfdetr/small_8class_v1/checkpoint_best_total.pth')
        efficient = self.model_paths.get('marica_dir', output / 'model_handoff/marica')
        dino = self.model_paths.get('dinov2_checkpoint', output / 'dinov2_attributes/mask_finetuned/best_dinov2_model.pt')
        fast = None if detector.is_file() else 'CHECKPOINT_MISSING'
        has_efficient = all((efficient / name).is_file() for name in ('best.pt', 'thresholds.json', 'metadata.json'))
        has_config = any((efficient / name).is_file() for name in ('calibration_config.json', 'calibration_config'))
        balanced = fast or (None if has_efficient and has_config else 'CHECKPOINT_MISSING')
        if not dino.is_file():
            detailed = 'LIVE_DINO_CHECKPOINT_MISSING'
        elif not ((self.dinov2_source / 'hubconf.py').is_file() and (self.dinov2_source / 'dinov2').is_dir()):
            detailed = 'DINO_SOURCE_UNAVAILABLE'
        else:
            detailed = balanced
        base = {'fast': fast, 'balanced': balanced, 'detailed': detailed}
        manifest = self.model_paths.get('experimental_subtype_manifest')
        subtype = None if manifest is not None and manifest.is_file() else 'CHECKPOINT_MISSING'
        return base | {f'{name}_subtype': code or subtype for name, code in base.items()}

    def start(self, photo_bytes: bytes, content_type: str, tracker=None, profile: str | None = None,
              *, live: bool = False) -> str:
        if live and (not self.continuous_live or tracker is None or tracker.max_frames is not None or profile is None):
            raise LocalFailure('TRACK_INVALID')
        if profile is not None and (tracker is None or self.worker is None):
            raise LocalFailure('PROFILE_INVALID')
        if profile is not None:
            from .profiles import get_profile
            try:
                get_profile(profile)
            except ValueError as exc:
                raise LocalFailure('PROFILE_INVALID') from exc
        if live and (missing := self.live_profiles()[profile]):
            raise LocalFailure(missing)
        ext = validate_image_bytes(photo_bytes, content_type, live=True) if live else validate_image_bytes(photo_bytes, content_type)
        with self.lock:
            if self.closed:
                raise LocalFailure('LOCAL_SERVER_UNAVAILABLE')
            if self.busy:
                raise InputError("Another photo is being analyzed; wait for it to finish.", code='ANALYSIS_BUSY')
            if live and self.unremoved_live_upload is not None:
                try:
                    self.unremoved_live_upload.unlink(missing_ok=True)
                except OSError as exc:
                    raise LocalFailure('STORAGE_UNAVAILABLE') from exc
                self.unremoved_live_upload = None
            # E10: the per-run frame budget is checked under the same lock as the
            # single in-flight job, so a tracking run can never queue frames.
            if tracker is not None and not tracker.reserve():
                raise LocalFailure('TRACK_LIMIT_REACHED')
            self.busy = True
            jid = secrets.token_hex(12)
            if live:
                if self.live_job is not None:
                    self.jobs.pop(self.live_job, None)
                self.live_job = jid
                self.live_done = threading.Event()
            job = {"status": "running", "lines": deque(maxlen=35), "result_url": None, "error": None,
                   "tracker": tracker, "tracking": None, "started": time.monotonic(),
                   # E11: only tracking frames use the opt-in worker (default: detailed).
                   "worker": self.worker is not None and tracker is not None,
                   "profile": (profile or 'detailed') if self.worker is not None and tracker is not None else None,
                   "worker_timing": None, "live": live, "live_frame": None}
            self.jobs[jid] = job
        # An upload created by this job must not remain on disk if storage or
        # worker startup fails. Never remove an existing file on 'xb' failure.
        photo = None
        created = False
        try:
            upload_root = Path(self.live_temp.name) if live and self.live_temp else self.root
            destination = upload_root / "uploads"
            destination.mkdir(parents=True, exist_ok=True)
            photo = destination / f"{jid}{ext}"
            with photo.open("xb") as fp:
                created = True
                fp.write(photo_bytes)
        except Exception as exc:
            removed = not created or self._discard_failed_upload(photo)
            with self.lock:
                if live and not removed:
                    self.unremoved_live_upload = photo
                self.busy = False
                del self.jobs[jid]
                if tracker is not None:
                    tracker.release()
                if live:
                    self.live_done.set()
            raise LocalFailure('STORAGE_UNAVAILABLE') from exc
        try:
            worker = threading.Thread(target=self._run, args=(jid, photo), daemon=True)
            worker.start()
        except Exception as exc:
            removed = self._discard_failed_upload(photo)
            with self.lock:
                if live and not removed:
                    self.unremoved_live_upload = photo
                self.busy = False
                del self.jobs[jid]
                if tracker is not None:
                    tracker.release()
                if live:
                    self.live_done.set()
            raise LocalFailure('ANALYSIS_START_FAILED') from exc
        return jid

    @staticmethod
    def _discard_failed_upload(photo: Path) -> bool:
        """Best-effort deletion of this job's newly created private upload."""
        try:
            photo.unlink(missing_ok=True)
            return True
        except OSError:
            # Keep the original storage/startup failure as the public error.
            return False

    def _run_worker(self, jid: str, photo: Path, profile: str) -> str:
        """E11: one request to the long-lived worker; failure fails only this frame."""
        with self.lock:
            self.jobs[jid]['lines'].append(
                f'Using the persistent model process (E11, experimental) · profile: {profile}.')
        reply = self.worker.analyze(jid, photo, profile)
        with self.lock:
            self.jobs[jid]['worker_timing'] = reply['timing']
            self.jobs[jid]['lines'].append('Checking the result record.')
        return reply['html']

    def shutdown(self) -> None:
        """Close the E11 worker and let an accepted live upload finish cleanup."""
        with self.lock:
            self.closed = True
            done = self.live_done
        try:
            if self.worker is not None:
                self.worker.shutdown()
        finally:
            drained = done is None or done.wait(timeout=10)
            if done is not None and drained:
                with self.lock:
                    if self.unremoved_live_upload is not None:
                        if self._discard_failed_upload(self.unremoved_live_upload):
                            self.unremoved_live_upload = None
            if drained and self.live_temp is not None:
                self.live_temp.cleanup()

    def _run_live(self, jid: str, photo: Path, profile: str) -> dict:
        reply = self.worker.analyze(jid, photo, profile, live=True)
        frame = reply['frame']
        width, height = frame['width'], frame['height']
        garments = frame['garments']
        if (type(width) is not int or type(height) is not int or width < 1 or height < 1
                or not isinstance(garments, list) or len(garments) > 32):
            raise LocalFailure('RESULT_INVALID')
        # Association is resolution independent; the overlay retains source pixels.
        detections = []
        for garment in garments:
            x1, y1, x2, y2 = garment['bbox_xyxy']
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise LocalFailure('RESULT_INVALID')
            detections.append(dict(garment, bbox_xyxy=[x1/width, y1/height, x2/width, y2/height]))
        with self.lock:
            job = self.jobs[jid]
            elapsed = round(time.monotonic() - job['started'], 3)
            record = job['tracker'].update(detections, timing={'analysis_seconds': elapsed})
            for garment, assignment in zip(garments, record['assignments'], strict=True):
                garment.update(track_id=assignment['track_id'], ambiguous=assignment['ambiguous'])
            frame.update(frames_analysed=record['frame'], analysis_seconds=elapsed, profile=profile, device=self.device)
        return frame

    def _run(self, jid: str, photo: Path) -> None:
        output, code, failure = None, None, 'MODEL_FAILED'
        live_frame = None
        with self.lock:
            job = self.jobs[jid]
            use_worker, profile, live = job.get('worker'), job.get('profile'), job.get('live')
        try:
            if live:
                live_frame = self._run_live(jid, photo, profile)
                return
            if use_worker:
                output = self._run_worker(jid, photo, profile)
                code = 0
            else:
                if self.continuous_live and self.device == 'cuda':
                    # A separate photo subprocess must not compete with cached live models.
                    self.worker.release_idle()
                command = analysis_command(photo, self.dinov2_source, self.root, self.device,
                                           **self.model_paths)
                if self.pipeline == 'yolo':
                    import sys
                    command = [sys.executable, '-u', str(ROOT / 'scripts/analyze_yolo_photo.py'),
                               '--image', str(photo), '--output-root', str(self.root),
                               '--device', self.device, '--checkpoint', str(self.checkpoint),
                               '--expected-sha256', self.checkpoint_sha256]
                with self.lock:
                    self.jobs[jid]['lines'].append('Starting the analysis process; the device is not switched automatically.')
                with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      encoding="utf-8", errors="replace", bufsize=1) as proc:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        # Raw text may contain private paths/tokens. Keep only a category
                        # and the private result pointer; never copy it to API/status.
                        line = line.rstrip()
                        if line.startswith('HTML: '):
                            output = line[6:]
                        category = classify_failure(line[:4096])
                        if category != 'MODEL_FAILED':
                            failure = category
                        progress = next((message for prefix, message in (
                            ('Segmenting with RF-DETR', 'The RF-DETR detection stage is running.'),
                            ('CPU mode can be slow', 'CPU selected; analysis can be slow and needs RAM.'),
                            ('Experimental subtype (E16)', 'The experimental subtype stage is running.'),
                            ('HTML: ', 'Checking the result record.'),
                        ) if line.startswith(prefix)), None)
                        if progress:
                            with self.lock:
                                self.jobs[jid]['lines'].append(progress)
                    code = proc.wait()
            if code != 0:
                raise LocalFailure(failure)
            # Match result to THIS invocation, not a prior run or another process.
            if output is None:
                raise LocalFailure('RESULT_MISSING')
            try:
                output = Path(output).resolve()
                relative = output.relative_to(self.root).parts
                if (len(relative) != 3 or not RUN_ID_PATTERN.fullmatch(relative[0])
                        or relative[1:] != ('photo_dashboard_live', 'index.html') or not output.is_file()):
                    raise LocalFailure('RESULT_INVALID')
                with output.open('r', encoding='utf-8-sig') as stream:
                    if not stream.read(512).lstrip().lower().startswith(('<!doctype html', '<html')):
                        raise LocalFailure('RESULT_INVALID')
            except UnicodeError as exc:
                raise LocalFailure('RESULT_INVALID') from exc
            except (ValueError, OSError) as exc:
                raise LocalFailure('RESULT_INVALID') from exc
            run_id = output.parent.parent.name
            url = f"/runs/{run_id}/photo_dashboard_live/index.html"
            tracking = self._track_frame(jid, output.parent.parent, url, failure=None)
            with self.lock:
                self.jobs[jid]["status"] = "done"
                self.jobs[jid]["result_url"] = url
                self.jobs[jid]['error'] = None
                self.jobs[jid]['tracking'] = tracking
        except Exception as err:
            category = err.code if isinstance(err, InputError) else classify_failure(type(err).__name__+': '+str(err))
            if live and category == 'GPU_MEMORY_EXHAUSTED':
                try:
                    self.worker.release_idle()
                except OSError:
                    # Keep the GPU failure visible even if scratch cleanup needs a retry.
                    pass
            info = error_info(category)
            # Preserve safe diagnostic hints used by legacy callers; no raw exception.
            diagnostic = ('Model finished but did not report result HTML' if info['code']=='RESULT_MISSING' else
                          'Unexpected output location' if info['code']=='RESULT_INVALID' else '')
            if type(code) is int and code != 0:
                diagnostic = f'Model process returned exit code {code}'
                info['exit_code'] = code
            tracking = self._track_frame(jid, None, None, failure=info['code'])
            with self.lock:
                self.jobs[jid]['error'] = info
                self.jobs[jid]["lines"].append(f"[{info['code']}] {info['message']} {diagnostic}"[:500])
                self.jobs[jid]['tracking'] = tracking
                self.jobs[jid]["status"] = "failed"
        finally:
            leftover = None
            if live:
                try:
                    photo.unlink(missing_ok=True)
                except OSError:
                    leftover = photo
            with self.lock:
                if leftover is not None:
                    self.unremoved_live_upload = leftover
                    job.update(status='failed', error=error_info('STORAGE_UNAVAILABLE'))
                elif live_frame is not None:
                    job.update(status='done', live_frame=live_frame)
                self.busy = False
                if live:
                    self.live_done.set()

    def _track_frame(self, jid: str, run_dir: Path | None, url: str | None, failure: str | None):
        """E10: feed THIS job's machine-readable result to its tracking run, if any.

        Reads only result.json (and the optional E16 subtype_e02.json) of the run
        this invocation reported; the dashboard HTML is never parsed. A tracking
        problem never changes the photo analysis outcome.
        """
        with self.lock:
            job = self.jobs.get(jid) or {}
            tracker = job.get('tracker')
            if tracker is None:
                return None
            elapsed = round(time.monotonic() - job['started'], 3)
            profile, worker_timing = job.get('profile'), job.get('worker_timing')
        timing = {'analysis_seconds': elapsed}
        if profile is not None:
            # E11: which stages ran is part of every frame record; skipped = unavailable.
            from .profiles import stage_plan
            timing['profile'] = profile
            timing['stage_plan'] = stage_plan(profile)
            timing['execution'] = 'e11-persistent-worker'
            if isinstance(worker_timing, dict):
                timing['worker'] = {k: worker_timing[k] for k in (
                    'model_load_seconds_this_frame', 'rfdetr_seconds', 'efficientnet_seconds',
                    'dinov2_seconds', 'report_seconds', 'worker_total_seconds') if k in worker_timing}
        try:
            if failure is not None:
                with self.lock:
                    tracker.record_failure(failure, timing)
                    return tracker.snapshot()
            from .garment_tracker import frame_detections
            report = json.loads((run_dir / 'dinov2_batch_live' / 'result.json').read_text(encoding='utf-8'))
            runtime = report.get('runtime_measurements') or {}
            if isinstance(runtime.get('pipeline_before_report_seconds'), (int, float)):
                timing['model_pipeline_seconds'] = runtime['pipeline_before_report_seconds']
            subtype_file = run_dir / 'subtype_e02.json'
            subtype = (json.loads(subtype_file.read_text(encoding='utf-8'))
                       if subtype_file.is_file() else None)
            detections = frame_detections(report, subtype, 'rfdetr:' + run_dir.name)
            with self.lock:
                tracker.update(detections, timing=timing, result_url=url)
                return tracker.snapshot()
        except Exception:
            with self.lock:
                try:
                    tracker.record_failure('TRACK_OBSERVATION_UNAVAILABLE', timing)
                except ValueError:
                    pass
                return tracker.snapshot()

    def status(self, jid: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                return None
            value = {"status": job["status"], "lines": list(job["lines"]),
                     "result_url": job["result_url"],
                     "error": dict(job['error']) if job.get('error') else None}
            if job.get('live'):
                value['live_frame'] = job.get('live_frame')
            elif job.get('tracker') is not None:
                value['tracking'] = job.get('tracking')
                if job.get('profile') is not None:
                    value['profile'] = job['profile']
            return value
