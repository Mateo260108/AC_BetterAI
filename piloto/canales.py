"""Memoria compartida con la app Lua que corre dentro del juego."""
import mmap
import struct
import time
from typing import NamedTuple

import numpy as np

VERSION_APP = 9
COCHES, CAMPOS = 24, 16


class Canal:
    def __init__(self, nombre, formato):
        self.f = struct.Struct(formato)
        self.m = mmap.mmap(-1, self.f.size, "Local\\PilotoAC." + nombre)

    def leer(self):
        return self.f.unpack(self.m[:self.f.size])

    def escribir(self, *v):
        self.m[:self.f.size] = self.f.pack(*v)


class Mandos(NamedTuple):
    """Lo que se le manda a un coche."""

    modo: int = 0            # 0 la IA de AC; 1 la IA de AC sin su agarre extra; 2 nuestro piloto
    volante: float = 0.0     # de -1 a 1, topes del coche
    gas: float = 0.0
    freno: float = 0.0
    sube: float = 20000.0    # rpm a las que cambia de marcha
    baja: float = 0.0


class Juego:
    """Lee todos los coches y manda las órdenes de los rivales. Sin órdenes durante 0,25 s, la app se
    los devuelve a la IA de AC."""

    def __init__(self):
        self.estado = Canal("Estado8", "<2I3i")
        self.lectura = Canal("Coches8", f"<I4if{COCHES * CAMPOS}f")
        self.ordenes = Canal("Rivales8", f"<If{COCHES}i{5 * COCHES}f")

    def info(self):
        return dict(zip(("version", "latido", "online", "fisica", "errores"), self.estado.leer()))

    def vivo(self):
        a = self.info()["latido"]
        time.sleep(0.15)
        return self.info()["latido"] != a

    def sec(self):
        """Número de la última lectura publicada; impar mientras el juego escribe."""
        return struct.unpack("<I", self.lectura.m[:4])[0]

    def coches(self):
        """Todos los coches (el 0 es el de quien juega), o None si no hay una lectura completa.

        Por coche: x, z, adelante x/z, velocidad x/z, largo, ancho, freno, vueltas, en pista, posición,
        gas, volante (grados), marcha, rpm."""
        for _ in range(5):
            v = self.lectura.leer()
            if v[0] % 2 == 0 and self.sec() == v[0]:
                return {"sec": v[0], "n": v[1], "empezada": bool(v[2]), "terminada": bool(v[3]),
                        "pausa": bool(v[4]), "t": v[5],
                        "coches": np.array(v[6:]).reshape(-1, CAMPOS)[:max(0, v[1])]}
        return None

    def enviar(self, ordenes, agarre=1.0):
        """ordenes: {coche: Mandos}."""
        modo, x = np.zeros(COCHES, int), np.zeros((5, COCHES))
        for k, o in ordenes.items():
            modo[k], x[:, k] = o.modo, o[1:]
        n = (self.ordenes.leer()[0] | 1) & 0xFFFFFFFF
        self.ordenes.escribir(n, agarre, *modo.tolist(), *x.ravel().tolist())
        self.ordenes.m[:4] = struct.pack("<I", (n + 1) & 0xFFFFFFFF)

    def soltar(self):
        self.enviar({})
