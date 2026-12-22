"""Lleva un coche por una línea siguiendo un perfil de velocidad: volante, gas y freno."""
import math

import numpy as np

from .estado import Orden
from .pista import G

DERIVA_MAX, DERIVA_MARGEN = 8.0, 4.5   # grados de la trasera a los que suelta el gas; empieza a recortar antes
CONTRAVOLANTE = 6.0    # grados de deriva desde los que contravolantea
GAS_SUBE_POR_S = 2.0   # tras soltarlo vuelve poco a poco: de golpe, la trasera da latigazos
SUBVIRAJE = 0.00014    # giro extra necesario al crecer v² (medido en AC)
MIRA_M = 7.0, 32.0     # a qué distancia mira para girar, como mínimo y como máximo


class Piloto:
    """Necesita `linea` (metros a la derecha de la de la pista) y `perfil` (m/s) en cada punto."""

    def __init__(self, pista, coche):
        self.pista, self.coche = pista, coche
        self.ganancia = 1.0  # respuesta real / esperada de la dirección, se aprende en marcha
        # Empuje del motor frente a lo que aguantan las ruedas motrices, por marcha y cada 0,5 m/s:
        # por encima de 1, a fondo patinan.
        v = np.arange(0, 160, 0.5)
        self.sobra = [(coche.motor(v, g) / (coche.traccion * coche.g(v))).tolist()
                      for g in range(1, len(coche.rpm_por_ms) + 1)]
        self.apura = max(0.6, max(self.sobra[0]))
        self.reiniciar()

    def reiniciar(self):
        self.i = None
        self._gas = 0.0
        self._volante = self._pred = self._giro = self.giro = 0.0
        self._ant = None

    def _aprender_direccion(self, e, dt):
        """Compara el giro real con el esperado y ajusta la ganancia despacio."""
        giro = float((e.adelante - self._ant.adelante) @ e.derecha) / dt
        self.giro += min(1.0, dt / 0.04) * (giro - self.giro)
        a = min(1.0, dt / 0.15)
        self._giro += a * (giro - self._giro)
        rueda = self._volante * math.radians(self.coche.giro_tope)
        self._pred += a * (math.tan(rueda) / self.coche.batalla - self._pred)
        if e.v > 8 and abs(self._pred) > 0.003 and abs(self._giro) * e.v < 0.8 * G:
            real = self._giro / e.v * (1 + SUBVIRAJE * e.v**2)
            error = real - self.ganancia * self._pred
            self.ganancia += 0.6 * dt * error * self._pred / (self._pred**2 + 1e-5)
            self.ganancia = min(2.0, max(0.5, self.ganancia))

    # --- lo que cambia quien hereda ---
    def _manejo(self, i):
        """(factor de anticipación, factor de giro, deriva máxima) en este punto."""
        return 1.0, 1.0, DERIVA_MAX

    def _gas_probado(self, e, p):
        """Gas que se sabe seguro en este punto aunque los límites generales digan menos."""
        return 0.0

    def _pedales(self, e, meta, i):
        error = meta - e.v
        gas = min(1.0, max(0.0, 0.25 * error + 0.15)) if error > -0.5 else 0.0
        return gas, min(1.0, max(0.0, -0.16 * (error + 0.7)))

    def decidir(self, e):
        p = self.pista.proyectar(e.pos, self.i)
        self.i = p.i
        dt = e.t - self._ant.t if self._ant else 0.0
        if 0 < dt < 0.2:
            self._aprender_direccion(e, dt)
        else:
            dt = 0.02

        # Dirección: arco que pasa por un punto adelantado de la línea.
        f_mira, f_giro, deriva_max = self._manejo(p.i)
        mira = f_mira * min(MIRA_M[1], max(MIRA_M[0], 4 + 0.45 * e.v))
        desvio = float(self.linea[self.pista.indice(p.s + mira)])
        r = self.pista.punto(p.s + mira, desvio, 0.8) - e.trasero
        kappa = 2 * float(r @ e.derecha) / max(1.0, float(r @ r))
        if float(r @ e.adelante) < 0:  # la línea queda detrás: giro a tope
            kappa = math.copysign(1.0, kappa)
        # Deriva del eje trasero: descuenta el giro, que a baja velocidad engaña.
        deriva = math.degrees(math.atan((e.v_lat - self.coche.batalla / 2 * self.giro) / e.v)) if e.v > 3 else 0.0
        rueda = math.atan(self.coche.batalla * f_giro * kappa * (1 + SUBVIRAJE * e.v**2) / self.ganancia)
        if abs(deriva) > CONTRAVOLANTE:                  # se cruza: gira hacia donde va
            rueda += math.radians(deriva - math.copysign(CONTRAVOLANTE, deriva))
        x = min(1.0, max(-1.0, rueda / math.radians(self.coche.giro_tope)))
        self._volante += min(4.2 * dt, max(-4.2 * dt, x - self._volante))

        # Velocidad: mira un poco por delante para compensar el retardo.
        j = self.pista.indice(p.s + 0.2 * e.v)
        meta = float(min(self.perfil[p.i], self.perfil[j]))
        if p.fuera > 0.3:
            meta = min(meta, max(20.0, 0.93 * e.v))      # sin clavar los frenos: perdería la trasera
        gas, freno = self._pedales(e, meta, j)
        lateral = min(1.0, e.v**2 * abs(kappa) / (0.85 * self.coche.lateral(e.v)))
        pedido = gas
        gas *= math.sqrt(1 - 0.8 * lateral**2)
        freno *= math.sqrt(1 - 0.6 * lateral**2)
        # Contra los trompos: en marchas cortas el motor puede más que las ruedas motrices, así que
        # girando se limita el gas; y se suelta si la trasera se va.
        recto = max(0.0, 1 - 6 * abs(self._volante))
        gas = min(gas, max(recto, (0.2 + 0.025 * e.v) / self.apura))
        gas = max(gas, min(pedido, self._gas_probado(e, p)))
        gas *= min(1.0, max(0.0, (deriva_max - abs(deriva)) / DERIVA_MARGEN))
        if not self.coche.tc and 0 < e.marcha <= len(self.sobra) and e.v > 8:
            # Sin control de tracción lo hace él: no pide más de lo que aguantan las ruedas, y si van
            # más rápidas que el coche es que patinan.
            gas = min(gas, 0.9 * math.sqrt(1 - 0.9 * lateral**2) / max(0.1, self.sobra[e.marcha - 1][int(2 * e.v)]))
            patina = e.rpm / (self.coche.rpm_por_ms[e.marcha - 1] * e.v) - 1
            gas *= min(1.0, max(0.2, (0.28 - patina) / 0.16))
        self._gas = gas = min(gas, self._gas + GAS_SUBE_POR_S * dt)
        self._ant = e
        return Orden(self._volante, gas, freno,
                     {"s": p.s, "lateral": p.lateral, "fuera": p.fuera, "meta": meta, "i": p.i})
