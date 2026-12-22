"""Telemetría de cada rival en datos/<carrera>/, para analizarla después. Solo si se pide."""
import numpy as np

COLUMNAS = ["t", "s", "lateral", "fuera", "x", "z", "v", "v_lat", "meta", "orden_volante", "orden_gas",
            "orden_freno", "volante", "gas", "freno", "marcha", "rpm", "modo", "riv_ds", "riv_lat", "riv_v"]
MODOS = ("libre", "seguir", "adelantar", "paralelo", "defender", "contra")


class Registro:
    def __init__(self, ruta):
        self.ruta, self.filas = ruta, []

    def anotar(self, e, o):
        x = o.extra
        self.filas.append([e.t, x["s"], x["lateral"], x["fuera"], *e.pos, e.v, e.v_lat, x["meta"], o.volante,
                           o.gas, o.freno, e.volante, e.gas, e.freno, e.marcha, e.rpm, MODOS.index(x["modo"]),
                           x["riv_ds"], x["riv_lat"], x["riv_v"]])

    def guardar(self):
        if self.filas:
            self.ruta.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.ruta, datos=np.array(self.filas, "f4"), columnas=COLUMNAS)
