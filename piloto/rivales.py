"""Los demás coches: lectura de lo que publica la app y seguimiento respecto a la pista."""
from dataclasses import dataclass

import numpy as np

from .estado import Estado


@dataclass
class Rival:
    """Lo que se ve de otro coche. Vectores en el plano (x, z) de AC."""

    id: int
    pos: np.ndarray
    v: float
    largo: float = 4.6
    ancho: float = 2.0


def rival_de(k, c):
    """Lo que ven los demás del coche k. `c`: su fila de Juego.coches()."""
    return Rival(k, c[:2].copy(), float(np.hypot(*c[4:6])), float(c[6]) or 4.6, float(c[7]) or 2.0)


def estado_de(c, t, batalla):
    """Lo que sabe el propio piloto de su coche."""
    ad = c[2:4] / max(1e-6, float(np.hypot(*c[2:4])))
    der = np.array([-ad[1], ad[0]])
    return Estado(t, c[:2].copy(), c[:2] - batalla / 2 * ad, ad, der, float(np.hypot(*c[4:6])),
                  float(c[4:6] @ der), float(c[12]), float(c[8]), float(c[13]), int(c[14]), int(c[15]))


TRAMO_M = 40.0


class Visto:
    """Un rival situado en la pista respecto al coche propio.

    `mapa` es el medidor de delta: por tramos de pista, a qué parte del ritmo propio pasa por ahí. Dice
    dónde frena antes o sale peor, y se aprende mirándolo, esté cerca o lejos."""

    def __init__(self, pista, vreal):
        self.pista, self.vreal = pista, vreal
        self.i, self.t, self.ritmo, self.v_lat, self.lat = None, None, 0.9, 0.0, 0.0
        self.tramo = np.minimum((pista.s / TRAMO_M).astype(int), int(pista.largo / TRAMO_M))
        self.mapa = np.full(self.tramo.max() + 1, np.nan)

    def actualizar(self, r, s_propia, t):
        p = self.pista.proyectar(r.pos, self.i)
        dt = 0.0 if self.t is None else t - self.t
        # Ritmo: su velocidad frente a la del piloto rápido en ese mismo punto.
        ritmo = min(1.05, max(0.05, r.v / max(5.0, float(self.vreal[p.i]))))
        if self.t is None or dt > 1.0:
            self.ritmo, self.v_lat = ritmo, 0.0
        elif dt > 0:
            self.ritmo += min(1.0, dt / 0.6) * (ritmo - self.ritmo)
            self.v_lat += min(1.0, dt / 0.2) * ((p.lateral - self.lat) / dt - self.v_lat)
        if dt > 0:
            b = self.tramo[p.i]
            self.mapa[b] = ritmo if np.isnan(self.mapa[b]) else \
                self.mapa[b] + min(1.0, dt / 0.4) * (ritmo - self.mapa[b])
        self.i, self.t, self.lat, self.fuera = p.i, t, p.lateral, p.fuera
        L = self.pista.largo
        self.ds = (p.s - s_propia + L / 2) % L - L / 2      # positivo = delante
        self.v, self.largo, self.ancho, self.id = r.v, r.largo, r.ancho, r.id
        return self

    def ritmo_en(self, idx):
        """Ritmo esperado en esos puntos: el medido, o el de ahora mismo donde aún no se le ha visto."""
        m = self.mapa[self.tramo[idx]]
        return np.where(np.isnan(m), self.ritmo, m)
