"""Coche simulado: modelo de bicicleta con neumáticos que saturan, con los datos físicos de cada coche.

Es donde se entrena: va cientos de veces más rápido que el juego. No conoce bordillos, baches,
peraltes ni temperaturas, así que lo aprendido aquí se corrige luego con lo que pasa en las carreras.
"""
import math

import numpy as np

from .estado import Estado, Orden
from .pista import G

H = 0.005                # s, paso de la física
CAMBIO_S = 0.12          # sin tracción mientras cambia


class CocheSimulado:
    def __init__(self, pista, coche, agarre=1.0, retardo=0.03, aprieta=1.0):
        """agarre: parte del que tendría. aprieta: respuesta de la dirección, por si no es la esperada."""
        self.pista, self.coche, self.retardo, self.t = pista, coche, retardo, 0.0
        self.b, self.a = coche.batalla * coche.peso_delante, coche.batalla * (1 - coche.peso_delante)
        self.iz = 0.95 * self.a * self.b                     # por kilo, como todas las fuerzas
        self.mu, self.mu_lon = agarre * coche.mu_lat, agarre * coche.mu_lon
        self.rigidez = [5.0 / x for x in coche.deriva]
        self.tope_rueda = math.radians(coche.giro_tope) * aprieta
        v = np.arange(0, 160, 0.5)
        self.motor = [None] + [coche.motor(v, g).tolist() for g in range(1, len(coche.rpm_por_ms) + 1)]
        self.atras = {"R": 1.0, "F": 0.0}.get(coche.motriz[0], 0.6)    # parte del empuje en las traseras
        self.aire = 1.0                                      # resistencia; menos de 1 a rebufo
        self.colocar(0.0)

    def colocar(self, s, lateral=0.0, v=0.0, giro=0.0):
        self.i = self.pista.indice(s)
        self.p = self.pista.punto(s) + lateral * self.pista.derecha[self.i]
        tx, tz = self.pista.tangente[self.i]
        self.psi = math.atan2(tz, tx) + giro
        self.vx, self.vy, self.r, self.rueda = float(v), 0.0, 0.0, 0.0    # r y vy positivos a la derecha
        r = self.coche.rpm_por_ms
        self.marcha = next((g for g in range(1, len(r)) if r[g - 1] * v < 0.93 * self.coche.limite_rpm), len(r))
        self.t_cambio, self.orden, self.cola = self.t, Orden(), []

    @property
    def rpm(self):
        return max(self.coche.ralenti, self.coche.rpm_por_ms[self.marcha - 1] * self.vx)

    def enviar(self, o):
        """Aplica la orden, y cambia de marcha a las rpm que diga, como hace la IA del juego."""
        self.cola.append((self.t + self.retardo, o))
        sube, baja = self.coche.umbrales(self.marcha, self.vx, o.gas, *o.extra.get("cambio", ()))
        if self.t >= self.t_cambio and (self.rpm > sube or self.rpm < baja):
            self.marcha += 1 if self.rpm > sube else -1
            self.t_cambio = self.t + CAMBIO_S

    def leer(self):
        f = np.array([math.cos(self.psi), math.sin(self.psi)])
        return Estado(self.t, self.p.copy(), self.p - self.b * f, f, np.array([-f[1], f[0]]),
                      math.hypot(self.vx, self.vy), self.vy, self.orden.gas, self.orden.freno,
                      self.orden.volante * self.coche.volante_tope, self.marcha, int(self.rpm))

    def avanzar(self, dt):
        c, a, b, mu = self.coche, self.a, self.b, self.mu
        x, z = self.p.tolist()
        for _ in range(max(1, round(dt / H))):
            self.t += H
            while self.cola and self.cola[0][0] <= self.t:
                self.orden = self.cola.pop(0)[1]
            o, vx, vy, r = self.orden, self.vx, self.vy, self.r
            self.rueda += min(1.2 * H, max(-1.2 * H, o.volante * self.tope_rueda - self.rueda))
            peso = G + c.carga * vx * vx
            tope, tope_lon = mu * peso, self.mu_lon * peso
            cambia = self.t < self.t_cambio
            pide = 0.0 if cambia else o.gas * self.motor[self.marcha][min(319, int(2 * vx))]
            aguanta = tope_lon * c.traccion / (c.mu_lon * G)
            motor = min(pide, aguanta)
            freno = min(o.freno * c.freno_g * G, tope_lon) + (c.retiene_g * G if o.gas < 0.05 and vx > 5 else 0.0)
            fx = motor - freno - c.resistencia * self.aire * vx * vx - 0.12 * (vx > 0.1)
            libre = math.sqrt(max(0.05, 1 - min(1.0, freno / tope_lon) ** 2))
            tras = a / (a + b) + max(0.0, 0.16 * fx / peso)            # peso detrás: al acelerar, más
            if not c.abs and o.freno * c.freno_g * G > tope_lon:       # ruedas bloqueadas: ni gira
                libre = 0.2
            # Lo que empujan las ruedas motrices se lo quitan al agarre lateral de su eje. El control de
            # tracción guarda una parte; sin él, si patinan se va casi todo.
            uso = pide / aguanta
            uso = min(uso, 0.8) if c.tc else min(uso, 0.8 + 0.4 * max(0.0, uso - 0.8), 0.97)
            if vx < 4:                                                 # cinemático a baja velocidad
                r = vx * math.tan(self.rueda) / (a + b)
                vy = r * b
            else:
                fd = (1 - tras) * tope * libre * math.sqrt(1 - ((1 - self.atras) * uso) ** 2) \
                    * math.tanh(self.rigidez[0] * (self.rueda - math.atan((vy + a * r) / vx)))
                ft = tras * tope * libre * math.sqrt(1 - (self.atras * uso) ** 2) \
                    * math.tanh(self.rigidez[1] * -math.atan((vy - b * r) / vx))
                r += H * (a * fd - b * ft) / self.iz
                vy += H * (fd + ft - vx * self.r)
            self.vx = max(0.0, vx + H * (fx + vy * self.r))
            self.vy, self.r = vy, r
            self.psi += H * r
            cs, sn = math.cos(self.psi), math.sin(self.psi)
            x, z = x + H * (self.vx * cs - vy * sn), z + H * (self.vx * sn + vy * cs)
        self.p = np.array([x, z])
        self.i = self.pista.proyectar(self.p, self.i).i
