"""Local requests between short-lived MCP adapters and a durable Windows host.

The pipe has an explicit Windows account ACL, rejects remote clients and uses
fresh challenge/response authentication. Only length-bounded JSON bytes cross
the boundary. Never unpickle peer data or inherit a client's standard streams.
"""

from __future__ import annotations

import _winapi
import contextlib
import hmac
import json
import msvcrt
import os
import secrets
import subprocess
import threading
import time
from multiprocessing.connection import PipeClient, PipeListener

import pywintypes
import win32api
import win32con
import win32crypt
import win32job
import win32pipe
import win32security

from automation.policy import Problem, canonical, check_entry
from automation.service import Service, runtime_id, safe_failure
from studio_config import APP, PYTHON, json_write

MAX_REQUEST = 2 * 1024 * 1024
MAX_RESPONSE = 1024 * 1024
MAX_CLIENTS = 16


def user_sid():
    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32con.TOKEN_QUERY)
    try:
        return win32security.ConvertSidToStringSid(
            win32security.GetTokenInformation(token, win32security.TokenUser)[0]
        )
    finally:
        token.Close()


class PrivatePipe(PipeListener):
    """Use Python's overlapped message framing with a restrictive access list."""

    def _new_handle(self, first=False):
        descriptor = win32security.ConvertStringSecurityDescriptorToSecurityDescriptor(
            f"D:P(A;;GA;;;{user_sid()})", win32security.SDDL_REVISION_1
        )
        attributes = pywintypes.SECURITY_ATTRIBUTES()
        attributes.SECURITY_DESCRIPTOR = descriptor
        attributes.bInheritHandle = False
        flags = _winapi.PIPE_ACCESS_DUPLEX | _winapi.FILE_FLAG_OVERLAPPED
        if first:
            flags |= _winapi.FILE_FLAG_FIRST_PIPE_INSTANCE
        mode = (
            win32pipe.PIPE_TYPE_MESSAGE
            | win32pipe.PIPE_READMODE_MESSAGE
            | win32pipe.PIPE_REJECT_REMOTE_CLIENTS
        )
        handle = win32pipe.CreateNamedPipe(
            self._address, flags, mode, 32, 65536, 65536, 5000, attributes
        )
        return handle.Detach()


def endpoint(profile):
    return profile.state / (profile.name + ".host.json")


@contextlib.contextmanager
def exclusive(profile):
    path = profile.state / (profile.name + ".host.lock")
    if path.exists():
        check_entry(path)
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise Problem(
                "ALREADY_RUNNING", "A job host is already running for this profile."
            ) from exc
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def receive(pipe, maximum, timeout):
    if not pipe.poll(timeout):
        raise TimeoutError("Pipe timeout.")
    return pipe.recv_bytes(maxlength=maximum)


def signed(key, challenge, body):
    return hmac.digest(key, challenge + body, "sha256") + body


def checked(key, challenge, message):
    if len(message) < 32 or not hmac.compare_digest(
        message[:32], hmac.digest(key, challenge + message[32:], "sha256")
    ):
        raise ValueError("Invalid local authentication.")
    return json.loads(message[32:])


def _handle(service, conn, key, stopping):
    nonce = secrets.token_bytes(32)
    conn.send_bytes(nonce)
    request = checked(key, nonce, receive(conn, MAX_REQUEST + 32, 10))
    op = request["name"]
    try:
        if op == "_stop":
            if not service.idle():
                raise Problem("BUSY", "Wait for jobs or cancel them before stopping the host.")
            stopping.set()
            result = {"stopping": True}
        elif op == "_ping":
            result = dict(ready=True, runtime=runtime_id())
        else:
            result = service.call(op, request["args"])
        response = {"ok": True, "result": result}
    except Exception as exc:
        response = {"ok": False, "error": safe_failure(exc, "plan").payload()}
    raw = canonical(response).encode("utf8")
    if len(raw) > MAX_RESPONSE:
        raw = canonical(
            {"ok": False, "error": Problem("TOO_LARGE", "Request a smaller result page.").payload()}
        ).encode()
    conn.send_bytes(signed(key, nonce + b"reply", raw))


def serve(profile, stay=False):
    """Run once per profile. A manually started host stays until explicitly stopped."""
    with exclusive(profile):
        addr = r"\\.\pipe\Warp." + secrets.token_hex(24)
        key = secrets.token_bytes(32)
        token = win32crypt.CryptProtectData(key, "Warp job host", None, None, None, 1).hex()
        listener = PrivatePipe(addr)
        registry = endpoint(profile)
        service = Service(profile)
        stop = threading.Event()
        users = threading.BoundedSemaphore(MAX_CLIENTS)
        last = time.monotonic()
        active = set()
        lock = threading.Lock()

        def respond(pipe):
            nonlocal last
            try:
                with pipe:
                    _handle(service, pipe, key, stop)
            except (ValueError, TypeError, OSError, EOFError, KeyError, pywintypes.error):
                pass
            finally:
                with lock:
                    active.discard(threading.current_thread())
                    last = time.monotonic()
                users.release()

        def accept():
            while not stop.is_set():
                users.acquire()
                try:
                    pipe = listener.accept()
                except (OSError, pywintypes.error):
                    users.release()
                    if not stop.is_set():
                        stop.set()
                    return
                with lock:
                    if stop.is_set():
                        pipe.close()
                        users.release()
                        return
                    thread = threading.Thread(target=respond, args=(pipe,), daemon=True)
                    active.add(thread)
                    thread.start()

        try:
            service.start()
            threading.Thread(target=accept, daemon=True, name="warp-pipe").start()
            json_write(
                registry,
                dict(
                    address=addr,
                    token=token,
                    pid=os.getpid(),
                    signature=profile.signature,
                    runtime=runtime_id(),
                    persistent=stay,
                ),
            )
            while not stop.wait(0.5):
                with lock:
                    if (
                        not stay
                        and not active
                        and service.idle()
                        and time.monotonic() - last > profile.limits["idle_seconds"]
                    ):
                        stop.set()
        finally:
            stop.set()
            with contextlib.suppress(OSError):
                registry.unlink()
            # No new calls may be admitted once shutdown begins. Wake the
            # blocking accept before releasing the last Windows pipe handle.
            with contextlib.suppress(Exception):
                PipeClient(addr).close()
            with lock:
                pending = list(active)
            for thread in pending:
                thread.join(12)
            service.shutdown()
            listener.close()


def _call(profile, name, args):
    registry = endpoint(profile)
    if check_entry(registry).st_size > 4096:
        raise ValueError("Invalid host data.")
    data = json.loads(registry.read_text("utf8"))
    address = data["address"]
    if not address.startswith(r"\\.\pipe\Warp.") or len(address) > 128:
        raise ValueError("Invalid address")
    key = win32crypt.CryptUnprotectData(bytes.fromhex(data["token"]), None, None, None, 1)[1]
    raw = canonical(dict(name=name, args=args)).encode("utf8")
    if len(raw) > MAX_REQUEST:
        raise Problem("TOO_LARGE", "Use a smaller photo list or folder.")
    with PipeClient(address) as conn:
        if win32pipe.GetNamedPipeServerProcessId(conn.fileno()) != data["pid"]:
            raise ValueError("Server changed")
        if name != "_stop" and (
            data["signature"] != profile.signature or data["runtime"] != runtime_id()
        ):
            raise Problem(
                "HOST_VERSION",
                "Stop the old job host when idle and restart it with this build and profile.",
            )
        nonce = receive(conn, 32, 5)
        conn.send_bytes(signed(key, nonce, raw))
        response = checked(key, nonce + b"reply", receive(conn, MAX_RESPONSE + 32, 120))
        if not response["ok"]:
            fault = response["error"]
            raise Problem(fault["code"], fault["message"], retryable=fault["retryable"])
        return response["result"]


def can_start_independent_host():
    """Do not place accepted work inside a client's kill-on-close Job Object."""
    try:
        if not win32job.IsProcessInJob(win32api.GetCurrentProcess(), None):
            return True
        info = win32job.QueryInformationJobObject(None, win32job.JobObjectExtendedLimitInformation)
        return not (
            info["BasicLimitInformation"]["LimitFlags"]
            & win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
    except pywintypes.error:
        return False


def start(profile):
    """Start under the caller's normal permissions, without inheriting stdio."""
    if not can_start_independent_host():
        raise Problem(
            "HOST_REQUIRED",
            "Start Warp.exe --job-host --profile "
            + profile.name
            + " separately. This client owns a kill-on-close process group.",
        )
    subprocess.Popen(
        [
            str(PYTHON),
            "-B",
            "-u",
            str(APP / "warp_mcp.py"),
            "--job-host",
            "--idle",
            "--profile",
            profile.name,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
        cwd=APP,
    )
    until = time.monotonic() + 12.0
    while time.monotonic() < until:
        time.sleep(0.12)
        try:
            if _call(profile, "_ping", {}).get("ready"):
                return
        except (OSError, EOFError, pywintypes.error):
            pass
    raise Problem(
        "HOST_UNAVAILABLE", "Check the local profile and start the Warp job host.", retryable=True
    )


def request(profile, name, args, auto=True):
    profile.check_current()
    try:
        if not endpoint(profile).is_file():
            if not auto:
                raise FileNotFoundError()
            start(profile)
        try:
            return _call(profile, name, args)
        except FileNotFoundError:
            # A host can die before clearing its endpoint. Retry only if
            # there was no server to receive the request. A lost response
            # must be retried by the client with the original request key.
            if not auto:
                raise
            start(profile)
            return _call(profile, name, args)
    except (OSError, EOFError, ValueError, KeyError, pywintypes.error) as exc:
        raise Problem(
            "HOST_UNAVAILABLE",
            "Restart the local host if necessary. Retry submissions with the same key.",
            retryable=True,
        ) from exc
