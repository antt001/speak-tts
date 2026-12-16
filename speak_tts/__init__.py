"""speak — read markdown/text aloud with local TTS (EN/HE/RU)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("speak-tts")
except PackageNotFoundError:  # running from a checkout without installing
    __version__ = "0+unknown"
