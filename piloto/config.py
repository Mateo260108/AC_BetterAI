import ctypes
import tomllib
from ctypes import wintypes
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ENTRENOS = RAIZ / "entrenamientos"


def cargar():
    with open(RAIZ / "config.toml", "rb") as f:
        return tomllib.load(f)


def documentos():
    """Carpeta de ajustes de Assetto Corsa."""
    buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
    ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf)
    return Path(buf.value) / "Assetto Corsa" / "cfg"
