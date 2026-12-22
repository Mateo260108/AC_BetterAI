"""Instala la app dentro del juego y crea la copia de un circuito que deja conducir a los rivales."""
import configparser
import os
import re
import shutil
import time
from pathlib import Path

from .config import RAIZ, documentos
from .pista import Pista
from .sesion import SUFIJO

ENLAZA_B = 1_000_000     # los archivos mayores no se copian: se enlazan, y no ocupan más disco
PERMISO = "\n[_SCRIPTING_PHYSICS]\nALLOW_APPS=1\n"


def instalar_app(ac):
    if not (Path(ac) / "acs.exe").exists():
        raise ValueError(f"Assetto Corsa no encontrado en {ac}. La ruta se configura en config.toml")
    destino = Path(ac) / "apps" / "lua" / "PilotoAC"
    shutil.copytree(RAIZ / "app_lua" / "PilotoAC", destino, dirs_exist_ok=True)
    print(f"App instalada en {destino}")


def devolver_volante(cfg=None, copias=RAIZ / "copias"):
    """Las versiones anteriores conducían tu coche con un mando virtual. Si AC sigue con esos controles,
    vuelve a poner los de tu volante."""
    cfg = cfg or documentos()
    activo, mio = cfg / "controls.ini", cfg / "controllers" / "savedsetups" / "Mi volante (antes de PilotoAC).ini"
    if not activo.exists() or not mio.exists():
        return
    c = configparser.ConfigParser(strict=False, interpolation=None, allow_no_value=True)
    c.read(activo, encoding="utf-8-sig")
    if "028E045E" not in c.get("CONTROLLERS", "PGUID0", fallback="").upper() or \
            c.get("STEER", "JOY", fallback="") != "0" or c.get("THROTTLE", "AXLE", fallback="") != "3":
        return
    copias.mkdir(exist_ok=True)
    copia = copias / time.strftime("controls_%Y%m%d_%H%M%S.ini")
    shutil.copy2(activo, copia)
    shutil.copyfile(mio, activo)
    print(f"Controles de AC: restaurado el perfil del volante. Copia del perfil del mando virtual en {copia}")


def _clonar(origen, destino):
    for f in origen.rglob("*"):
        g = destino / f.relative_to(origen)
        if f.is_dir():
            continue
        g.parent.mkdir(parents=True, exist_ok=True)
        g.unlink(missing_ok=True)                 # nunca se escribe sobre un enlace: cambiaría el original
        if f.stat().st_size > ENLAZA_B:
            try:
                os.link(f, g)
                continue
            except OSError:
                pass
        shutil.copy2(f, g)


def crear_circuito(ac, pista, trazado=""):
    """Copia el circuito con otro nombre y permiso para que la app gobierne a los rivales. El original no
    se toca, así que sigue valiendo para jugar online."""
    pistas = Path(ac) / "content" / "tracks"
    origen = pistas / pista / trazado
    Pista.desde_ai(origen / "ai" / "fast_lane.ai")           # avisa si no existe o no es un circuito cerrado
    superficies = (origen / "data" / "surfaces.ini").read_text(encoding="utf-8-sig", errors="replace")
    superficies, cambios = re.subn(r"(\[SURFACE_0\][^\[]*?WAV_PITCH\s*=)[^\r\n]*", r"\g<1>extended-0", superficies, count=1)
    if not cambios:
        raise ValueError(f"Formato de surfaces.ini no compatible en {pista}: circuito no creado")
    if trazado:
        destino, ui = origen.with_name(trazado + SUFIJO), pistas / pista / "ui"
        ui, ui_nueva = ui / trazado, ui / (trazado + SUFIJO)
        _clonar(origen, destino)
        _clonar(ui, ui_nueva)
        shutil.copy2(pistas / pista / f"models_{trazado}.ini", pistas / pista / f"models_{trazado + SUFIJO}.ini")
    else:                                       # sin trazados: hace falta otra carpeta de circuito
        destino = pistas / (pista + SUFIJO)
        ui_nueva = destino / "ui"
        _clonar(origen, destino)
        if not (destino / "models.ini").exists():
            (destino / "models.ini").write_text(f"[MODEL_0]\nFILE={pista}.kn5\nPOSITION=0,0,0\nROTATION=0,0,0\n")
        luces = Path(ac) / "extension" / "config" / "tracks" / "loaded" / f"{pista}.ini"
        propias = destino / "extension" / "ext_config.ini"
        if luces.exists() and not propias.exists():          # lo que CSP añade a ese circuito
            propias.parent.mkdir(exist_ok=True)
            shutil.copy2(luces, propias)
    (destino / "data" / "surfaces.ini").write_text(superficies + PERMISO, encoding="utf-8")
    ficha = (ui_nueva / "ui_track.json").read_text(encoding="utf-8-sig", errors="replace")
    ficha = re.sub(r'("name"\s*:\s*")([^"]*)', r"\1\2 (PilotoAC)", ficha, count=1)
    (ui_nueva / "ui_track.json").write_text(ficha, encoding="utf-8")
    print(f"Circuito preparado: {destino}. Nombre en Content Manager: «... (PilotoAC)».")
    return destino
