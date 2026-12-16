"""Minimal JSON IPC client for mpv, which plays the audio headlessly."""

import json
import socket
import subprocess
import threading
import time


class MpvIPC:
    """Minimal thread-safe JSON IPC client for a running mpv --input-ipc-server."""

    def __init__(self, sock_path: str, proc: subprocess.Popen, timeout: float = 15.0):
        self.sock = socket.socket(socket.AF_UNIX)
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.sock.connect(sock_path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("mpv IPC socket did not appear") from None
                time.sleep(0.1)
        self.sock.settimeout(5.0)  # a wedged mpv must raise, not hang the UI
        self.buf = b""
        self.rid = 0
        self.lock = threading.Lock()

    def cmd(self, *args):
        with self.lock:
            self.rid += 1
            payload = json.dumps({"command": list(args), "request_id": self.rid})
            self.sock.sendall(payload.encode() + b"\n")
            while True:
                while b"\n" not in self.buf:
                    data = self.sock.recv(4096)
                    if not data:
                        raise ConnectionResetError("mpv closed IPC")
                    self.buf += data
                line, self.buf = self.buf.split(b"\n", 1)
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("request_id") == self.rid:  # skip async event messages
                    return obj.get("data")

    def get(self, prop: str):
        try:
            return self.cmd("get_property", prop)
        except (TimeoutError, socket.timeout):
            return None
        except Exception:
            return None
