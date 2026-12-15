"""E11 server-side manager for the opt-in long-lived inference worker; no model imports.

* Lazy: the worker process starts on the first tracking frame that needs it.
* One request at a time (the studio's single in-flight lock already guarantees it;
  this class has its own lock as well). No queue, no background capture.
* A response must echo THIS request id; anything else (timeout, EOF, malformed or
  mismatched line) kills the process and fails only this frame with WORKER_FAILED.
  The next frame starts a fresh process; the photo/E09 path never uses the worker.
* Bounded lifetime: the process is terminated after ``idle_seconds`` without a
  request and on server shutdown, so cached models never stay resident forever.
* The worker's stderr is discarded (library logs may contain private paths).
"""
from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from .errors import LocalFailure
from .model_invocation import ROOT

PROTOCOL = 'e11-worker-v1'


def worker_command(output_root: Path, dinov2_source: Path, *, rfdetr_checkpoint: Path | None = None,
                   marica_dir: Path | None = None, dinov2_checkpoint: Path | None = None,
                   rfdetr_sha256: str | None = None, device: str = 'cpu',
                   subtype_manifest: Path | None = None) -> list[str]:
    command = [sys.executable, '-u', str(ROOT / 'scripts/local_app_worker.py'),
               '--output-root', str(output_root), '--dinov2-repo', str(dinov2_source),
               '--device', device]
    for flag, value in (('--rfdetr-checkpoint', rfdetr_checkpoint), ('--marica-dir', marica_dir),
                        ('--dinov2-checkpoint', dinov2_checkpoint), ('--rfdetr-sha256', rfdetr_sha256),
                        ('--experimental-subtype-manifest', subtype_manifest)):
        if value is not None:
            command.extend((flag, str(value)))
    return command


class PersistentWorker:
    def __init__(self, command: list[str], *, idle_seconds: float = 300., ready_timeout: float = 300.,
                 frame_timeout: float = 1800., live_scratch_root: Path | None = None,
                 popen=subprocess.Popen, clock=time.monotonic):
        if not (5 <= idle_seconds <= 3600 and ready_timeout > 0 and frame_timeout > 0):
            raise ValueError('Invalid worker limits')
        self.command = list(command)
        self.idle_seconds, self.ready_timeout, self.frame_timeout = idle_seconds, ready_timeout, frame_timeout
        self._popen, self._clock = popen, clock
        self._lock = threading.Lock()
        self._proc = None
        self._lines: queue.Queue | None = None
        self._timer: threading.Timer | None = None
        self._live_scratch_root = live_scratch_root
        self._live_scratch: TemporaryDirectory | None = None
        self._closed = False
        self.stats = {'starts': 0, 'frames': 0, 'failures': 0, 'idle_shutdowns': 0}

    # -- process lifecycle -------------------------------------------------------
    def _spawn(self) -> None:
        command = self.command
        if self._live_scratch_root is not None:
            self._live_scratch = TemporaryDirectory(prefix='.camera-worker-', dir=self._live_scratch_root)
            command = [*command, '--live-scratch-root', self._live_scratch.name]
        proc = self._popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, encoding='utf-8', errors='replace', bufsize=1)
        lines: queue.Queue = queue.Queue()

        def pump():
            try:
                for line in proc.stdout:
                    lines.put(line)
            except (OSError, ValueError):
                pass
            finally:
                lines.put(None)
        threading.Thread(target=pump, daemon=True).start()
        self._proc, self._lines = proc, lines
        self.stats['starts'] += 1
        ready = self._read(self.ready_timeout)
        if not (isinstance(ready, dict) and ready.get('protocol') == PROTOCOL and ready.get('ready') is True):
            code = ready.get('code') if isinstance(ready, dict) and ready.get('ready') is False else None
            self._kill()
            raise LocalFailure(code if code in ('CHECKPOINT_MISSING', 'CUDA_UNAVAILABLE',
                                                'DEPENDENCY_UNAVAILABLE', 'STORAGE_UNAVAILABLE')
                               else 'WORKER_FAILED')

    def _read(self, timeout: float):
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            return None
        if line is None:
            return None
        try:
            return json.loads(line)
        except ValueError:
            return None

    def _kill(self) -> None:
        proc, self._proc, self._lines = self._proc, None, None
        # The child owns its per-frame scratch and removes it before replying.
        # The parent also owns the process directory so timeout/kill cannot orphan it.
        try:
            self._stop_process(proc)
        finally:
            if self._live_scratch is not None:
                self._live_scratch.cleanup()
                self._live_scratch = None

    @staticmethod
    def _stop_process(proc) -> None:
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
        try:
            if proc.stdout:
                proc.stdout.close()
        except (OSError, ValueError):
            pass

    def _arm_idle(self) -> None:
        self._cancel_idle()
        timer = threading.Timer(self.idle_seconds, lambda: self._idle_stop(timer))
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _cancel_idle(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _idle_stop(self, timer: threading.Timer | None = None) -> None:
        # Never interrupts a running frame: the lock is held for the whole request.
        with self._lock:
            if timer is not None and self._timer is not timer:
                return
            self._cancel_idle()
            if self._proc is not None:
                self.stats['idle_shutdowns'] += 1
                self._kill()

    # -- public API -------------------------------------------------------------
    def analyze(self, request_id: str, image: Path, profile: str, *, live: bool = False) -> dict:
        with self._lock:
            if self._closed:
                raise LocalFailure('WORKER_FAILED')
            self._cancel_idle()
            try:
                if self._proc is None or self._proc.poll() is not None:
                    self._kill()
                    try:
                        self._spawn()
                    except OSError as exc:
                        self._kill()
                        raise LocalFailure('WORKER_FAILED') from exc
                try:
                    request = {'id': request_id, 'image': str(image), 'profile': profile}
                    if live:
                        request['live'] = True
                    self._proc.stdin.write(json.dumps(request) + '\n')
                    self._proc.stdin.flush()
                except (OSError, ValueError, AttributeError) as exc:
                    self._kill()
                    raise LocalFailure('WORKER_FAILED') from exc
                reply = self._read(self.frame_timeout)
                if not isinstance(reply, dict) or reply.get('id') != request_id:
                    self._kill()  # timeout/EOF/stale or foreign line: never trust later output
                    raise LocalFailure('WORKER_FAILED')
                if reply.get('ok') is not True:
                    self.stats['failures'] += 1
                    raise LocalFailure(reply.get('code') or 'MODEL_FAILED')
                key, expected = ('frame', dict) if live else ('html', str)
                if not isinstance(reply.get(key), expected):
                    self._kill()
                    raise LocalFailure('RESULT_MISSING')
                self.stats['frames'] += 1
                timing = reply.get('timing') if isinstance(reply.get('timing'), dict) else {}
                return {key: reply[key], 'timing': timing}
            except LocalFailure as exc:
                if exc.code == 'WORKER_FAILED':
                    self.stats['failures'] += 1
                raise
            finally:
                if not self._closed and self._proc is not None:
                    self._arm_idle()

    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel_idle()
            self._kill()

    def release_idle(self) -> None:
        """Release cached models before another pipeline uses the device."""
        with self._lock:
            self._cancel_idle()
            self._kill()
