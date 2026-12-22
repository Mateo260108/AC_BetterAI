"""Monta el piloto de cada rival: los datos de su coche, lo entrenado en ese circuito y su perfil."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .coche import cargar_coche
from .config import ENTRENOS
from .perfiles import Perfil
from .pista import Pista
from .referencia import PilotoReferencia, Referencia
from .tactica import PilotoCarrera

AFLOJA, AFLOJA_MAX = 0.01, 0.04    # por cada vez que uno se sale solo en una curva; y tope por carrera
RITMO_MIN = 0.8


class Equipo:
    def __init__(self, sesion, cfg, solo_base=False, entrenos=ENTRENOS):
        self.sesion, self.cfg, self.solo_base, self.entrenos = sesion, cfg, solo_base, entrenos
        self.ac = Path(cfg["juego"]["ruta"])
        self.pista = Pista.desde_ai(sesion.carpeta(self.ac) / "ai" / "fast_lane.ai")
        self.modelos = {}        # modelo: (coche, referencia, parámetros, ritmo de cada curva, si está entrenado)

    def carpeta(self, modelo):
        return self.entrenos / self.sesion.entreno(modelo)

    def _ruta_carreras(self, modelo, entrenado):
        return self.carpeta(modelo) / f"carreras_{'entrenado' if entrenado else 'base'}.json"

    def modelo(self, id):
        if id not in self.modelos:
            coche = cargar_coche(self.ac, id)
            guardado = None if self.solo_base else Referencia.abrir(self.pista, self.carpeta(id))
            ref = guardado[0] if guardado else Referencia.calculada(self.pista, coche)
            params = guardado[1] if guardado else ref.parametros(coche)
            ruta, ritmo = self._ruta_carreras(id, bool(guardado)), np.ones(ref.n_curvas)
            if ruta.exists():
                visto = json.loads(ruta.read_text(encoding="utf-8"))["ritmo"]
                ritmo = np.array(visto) if len(visto) == ref.n_curvas else ritmo
            self.modelos[id] = coche, ref, params, ritmo, bool(guardado)
        return self.modelos[id]

    def perfil(self, k):
        x = self.sesion.coches[k]
        return Perfil(x.fuerza, x.agresividad, x.nombre)

    def crear(self, k, ver, largo=4.6, ancho=2.0):
        """Piloto del coche k. `ver()` da los demás coches."""
        coche, ref, params, ritmo, _ = self.modelo(self.sesion.coches[k].modelo)
        base, perfil = PilotoReferencia(self.pista, coche, ref), self.perfil(k)
        base.usar(params, ritmo * perfil.ritmo(ref.n_curvas, self.cfg["fuerza"]))
        return PilotoCarrera(self.pista, self.cfg["carrera"], base, ver, perfil, largo, ancho)

    def aprender(self, salidas):
        """salidas: [(coche, curva)] de quienes se salieron sin nadie cerca. En la próxima carrera, los de
        ese modelo irán algo más despacio ahí: lo que no cuadra es el simulador, no el piloto."""
        avisos = []
        for (id, curva), veces in Counter((self.sesion.coches[k].modelo, c) for k, c in salidas).items():
            _, _, _, ritmo, entrenado = self.modelo(id)
            ritmo[curva] = max(RITMO_MIN, ritmo[curva] - min(AFLOJA_MAX, AFLOJA * veces))
            ruta = self._ruta_carreras(id, entrenado)
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_text(json.dumps({"ritmo": np.round(ritmo, 4).tolist()}), encoding="utf-8")
            avisos.append(f"{id}, curva {curva + 1}: irá al {100 * ritmo[curva]:.0f} % de su ritmo.")
        return avisos
