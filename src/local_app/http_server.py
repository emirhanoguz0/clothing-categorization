"""EXP-018 loopback HTTP routes and security headers; no model imports."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

from .results import MIME, safe_result_path
from .studio import LocalStudio
from .upload import InputError, MAX_LIVE_BYTES, MAX_PHOTO_BYTES
from .view import launcher_html, unlock_html
from .errors import error_info
from .garment_tracker import GarmentTracker
from .profiles import PROFILES

TRACK_RUN = re.compile(r'[0-9a-f]{32}')

HTTP_ERRORS = {
    'This app is accessible only via 127.0.0.1': 'LOCAL_ACCESS_REQUIRED',
    'Invalid local session token': 'SESSION_INVALID', 'Job not found': 'JOB_NOT_FOUND',
    'Invalid output path': 'REPORT_UNAVAILABLE', 'Report file unavailable': 'REPORT_UNAVAILABLE',
    'Not found': 'NOT_FOUND', 'Endpoint not found': 'NOT_FOUND',
    'Invalid request origin': 'ORIGIN_INVALID', 'Invalid upload length': 'INPUT_INVALID',
    'Upload exceeds 30 MiB or is empty': 'PHOTO_SIZE_INVALID', 'Incomplete upload': 'UPLOAD_INCOMPLETE',
}


def authorized_host(host: str, expected_port: int) -> bool:
    return host == f"127.0.0.1:{expected_port}"

def create_server(studio: LocalStudio, port: int = 8765, *, require_code: bool = True) -> ThreadingHTTPServer:
    """require_code=False: a loopback visit to / opens a session directly (no code page); CSRF/Origin checks stay."""
    if not 1024 <= port <= 65535:
        raise ValueError("Use an unprivileged port 1024..65535")
    bootstrap = secrets.token_urlsafe(32)
    cookie_name = 'gl_' + secrets.token_hex(12)
    sessions = {}
    session_lock = threading.RLock()
    # The old experimental flag controls only the legacy finite tracking protocol.
    webcam = bool(getattr(studio, 'experimental_webcam', False))
    synthetic_live = bool(getattr(studio, 'synthetic_live', False))
    physical_webcam = bool(getattr(studio, 'physical_webcam', False))
    continuous_live = synthetic_live or physical_webcam

    class Handler(BaseHTTPRequestHandler):
        server_version = "LocalAppLocal/1.0"

        def send_bytes(self, data: bytes, mime: str = "application/json",
                       status: int = 200, cookie: str | None = None, *,
                       photo_preview: bool = False, camera: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Permissions-Policy", f"camera={'(self)' if camera else '()'}, microphone=()")
            if cookie is not None:
                self.send_header('Set-Cookie', f'{cookie_name}={cookie}; Path=/; HttpOnly; SameSite=Strict; Max-Age=28800')
            policy = ("default-src 'self' 'unsafe-inline' data:; object-src 'none'; "
                      "frame-ancestors 'none'; base-uri 'none'")
            if photo_preview:
                policy += "; img-src 'self' data: blob:"
            self.send_header("Content-Security-Policy", policy)
            self.end_headers()
            self.wfile.write(data)

        def fail(self, error: str, code: int = 400) -> None:
            info = error_info(HTTP_ERRORS.get(error, error))
            self.send_bytes(json.dumps({"error": info['message'], 'error_code': info['code'],
                                       'action': info['action']}, ensure_ascii=False).encode(),
                            "application/json; charset=utf-8", code)

        def allowed(self) -> bool:
            hosts = self.headers.get_all('Host') or []
            origins = self.headers.get_all('Origin') or []
            sites = self.headers.get_all('Sec-Fetch-Site') or []
            if (len(hosts) != 1 or not authorized_host(hosts[0], port)
                    or self.client_address[0] != "127.0.0.1"):
                self.fail("This app is accessible only via 127.0.0.1", 403)
                return False
            if (len(origins) > 1 or (origins and origins != [f'http://127.0.0.1:{port}'])
                    or len(sites) > 1 or (sites and sites[0] not in ('none', 'same-origin'))):
                self.fail("Invalid request origin", 403)
                return False
            return True

        def session(self):
            headers = self.headers.get_all('Cookie') or []
            if len(headers) != 1: return None
            values = []
            for item in headers[0].split(';'):
                key, separator, value = item.strip().partition('=')
                if separator and key == cookie_name: values.append(value)
            if len(values) != 1: return None
            with session_lock:
                value = sessions.get(values[0])
                if value and value['expires'] > time.monotonic(): return value
                if value: del sessions[values[0]]
            return None

        def authenticated(self, *, csrf=False):
            session = self.session()
            tokens = self.headers.get_all('X-Garment-Token') or []
            if not session or (csrf and (len(tokens) != 1 or not tokens[0].isascii()
                                         or not secrets.compare_digest(tokens[0], session['csrf']))):
                self.fail('Invalid local session token', 403)
                return None
            return session

        def do_GET(self) -> None:
            if not self.allowed():
                return
            path = urlsplit(self.path).path
            if path == "/":
                session = self.session()
                new_cookie = None
                if session is None and not require_code:
                    new_cookie = secrets.token_urlsafe(32)
                    session = {'csrf': secrets.token_urlsafe(32), 'jobs': set(), 'expires': time.monotonic()+28800}
                    with session_lock:
                        sessions[new_cookie] = session
                page = (launcher_html(session['csrf'], getattr(studio, 'pipeline', 'three-model'),
                                      experimental_subtype=('c08' if getattr(studio, 'model_paths', {}).get(
                                          'experimental_subtype_manifest') else getattr(studio, 'experimental_subtype', False)),
                                      synthetic_live=synthetic_live,
                                      physical_webcam=physical_webcam,
                                      live_profiles=studio.live_profiles() if continuous_live else None)
                        if session else unlock_html())
                self.send_bytes(page.encode("utf-8"),
                                "text/html; charset=utf-8", cookie=new_cookie, photo_preview=session is not None,
                                camera=physical_webcam and session is not None)
                return
            if path.startswith("/api/status/"):
                session = self.authenticated(csrf=True)
                if not session: return
                job_id = path.rsplit("/", 1)[-1]
                with session_lock:
                    owned = job_id in session['jobs'] or job_id == session.get('live_job')
                status = studio.status(job_id) if owned else None
                if status is None:
                    self.fail("Job not found", 404)
                else:
                    self.send_bytes(json.dumps(status, ensure_ascii=False).encode(),
                                    "application/json; charset=utf-8")
                return
            if path.startswith("/runs/"):
                session = self.authenticated()
                if not session: return
                pieces = path.split("/", 3)
                if len(pieces) != 4:
                    self.fail("Invalid output path", 404)
                    return
                with session_lock: job_ids = tuple(session['jobs'])
                owned = any((s := studio.status(jid)) and s.get('status') == 'done'
                            and s.get('result_url') == f'/runs/{pieces[2]}/photo_dashboard_live/index.html'
                            for jid in job_ids)
                if not owned:
                    self.fail('Report file unavailable', 404)
                    return
                try:
                    file = safe_result_path(studio.root, pieces[2], pieces[3])
                    self.send_bytes(file.read_bytes(),
                                    MIME[file.suffix.lower()])
                except (InputError, OSError):
                    self.fail("Report file unavailable", 404)
                return
            self.fail("Not found", 404)

        def do_POST(self) -> None:
            if not self.allowed():
                return
            if self.headers.get_all('Origin') != [f"http://127.0.0.1:{port}"]:
                self.fail("Invalid request origin", 403)
                return
            if self.path == '/unlock':
                lengths = self.headers.get_all('Content-Length') or []
                if (len(lengths) != 1 or len(lengths[0]) > 4 or not lengths[0].isascii() or not lengths[0].isdigit()
                        or not 0 < int(lengths[0]) <= 1024 or self.headers.get('Transfer-Encoding') is not None
                        or self.headers.get_all('Content-Type') != ['application/json']):
                    self.fail('Invalid local session token', 403); return
                try:
                    raw = self.rfile.read(int(lengths[0])); value = json.loads(raw)
                    code = value.get('code') if isinstance(value, dict) and set(value) == {'code'} else None
                    valid = isinstance(code, str) and code.isascii() and secrets.compare_digest(code, bootstrap)
                except (ValueError, TypeError, UnicodeError): valid = False
                if not valid:
                    self.fail('Invalid local session token', 403); return
                cookie = secrets.token_urlsafe(32)
                with session_lock:
                    sessions[cookie] = {'csrf': secrets.token_urlsafe(32), 'jobs': set(), 'expires': time.monotonic()+28800}
                self.send_bytes(b'{"unlocked":true}', cookie=cookie)
                return
            session = self.authenticated(csrf=True)
            if not session: return
            if self.path != "/api/analyze":
                self.fail("Endpoint not found", 404)
                return
            live_headers = self.headers.get_all('X-Garment-Live') or []
            live = bool(live_headers)
            if live and (not continuous_live or live_headers != ['1']):
                self.fail('TRACK_INVALID', 400)
                return
            lengths = self.headers.get_all('Content-Length') or []
            try:
                if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit() or self.headers.get('Transfer-Encoding') is not None:
                    raise ValueError()
                size = int(lengths[0])
            except ValueError:
                self.fail("Invalid upload length")
                return
            if not 0 < size <= (MAX_LIVE_BYTES if live else MAX_PHOTO_BYTES):
                self.fail('LIVE_FRAME_INVALID' if live else 'PHOTO_SIZE_INVALID', 413)
                return
            ctype = self.headers.get("Content-Type", "").lower()
            try:
                photo = self.rfile.read(size)
            except (OSError, MemoryError):
                self.fail('UPLOAD_INCOMPLETE')
                return
            if len(photo) != size:
                self.fail("Incomplete upload")
                return
            # E10 (experimental webcam only): optional tracking-run header on the SAME
            # endpoint. One run per session; a new run id replaces the previous run.
            tracker = None
            runs = self.headers.get_all('X-Garment-Track-Run') or []
            # E11: optional profile, only with a tracking run and the opt-in worker.
            # A run keeps the profile it started with; it can never change mid-run.
            profiles = self.headers.get_all('X-Garment-Profile') or []
            profile = None
            if profiles:
                if (len(profiles) != 1 or not runs or not getattr(studio, 'persistent_worker', False)
                        or profiles[0] not in PROFILES):
                    self.fail('PROFILE_INVALID', 400)
                    return
                profile = profiles[0]
            if live and (len(runs) != 1 or not TRACK_RUN.fullmatch(runs[0]) or profile is None):
                self.fail('TRACK_INVALID', 400)
                return
            if runs and not live:
                if (not webcam or len(runs) != 1 or not runs[0].isascii()
                        or not TRACK_RUN.fullmatch(runs[0])):
                    self.fail('TRACK_INVALID', 400)
                    return
                with session_lock:
                    current = session.get('track')
                    if current is None or current[0] != runs[0]:
                        current = (runs[0], GarmentTracker(), profile)
                        session['track'] = current
                    elif current[2] != profile:
                        self.fail('PROFILE_INVALID', 400)
                        return
                    tracker = current[1]
            try:
                if live:
                    with session_lock:
                        current = session.get('live_track')
                        if current is None or current[0] != runs[0]:
                            current = (runs[0], GarmentTracker(max_frames=None), profile)
                        if current[2] != profile:
                            raise InputError('A live run cannot change profiles', code='PROFILE_INVALID')
                        job_id = studio.start(photo, ctype, tracker=current[1], profile=profile, live=True)
                        session.update(live_track=current, live_job=job_id)
                elif tracker is None:
                    job_id = studio.start(photo, ctype)
                elif profile is None:
                    job_id = studio.start(photo, ctype, tracker=tracker)
                else:
                    job_id = studio.start(photo, ctype, tracker=tracker, profile=profile)
            except InputError as exc:
                self.fail(exc.code, 409)
                return
            except MemoryError:
                self.fail('HOST_MEMORY_EXHAUSTED', 500)
                return
            except ImportError:
                self.fail('DEPENDENCY_UNAVAILABLE', 500)
                return
            except Exception:
                self.fail('INTERNAL_ERROR', 500)
                return
            if not live:
                with session_lock:
                    session['jobs'].add(job_id)
            self.send_bytes(json.dumps({"job_id": job_id}).encode(), "application/json", 202)

        def log_message(self, fmt: str, *args) -> None:
            # Do not log user upload contents, original filenames or tokens.
            # Arbitrary request paths/query strings can also contain secrets.
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.bootstrap_code = bootstrap
    return server
