"""Model/voice downloads into the XDG data directory."""

import os
import shutil
import sys
import urllib.request

DATA_HOME = os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share"))


def download(url: str, dest: str, label: str):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"speak: downloading {label}\n  → {dest}", file=sys.stderr)
    tmp = dest + ".part"
    try:
        # timeout applies per socket operation: a stalled connection fails
        # instead of hanging forever, while slow-but-moving downloads continue
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f, 1 << 20)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
