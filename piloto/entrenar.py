"""Mejora los tiempos de un coche en un circuito, en el simulador y con varios procesos a la vez.

Parte de lo que ya sabe hacer y prueba cambios en cada curva: velocidades, frenada, línea y gas. Cada
tramo abarca una curva y su recta, así que una vuelta son tantas pruebas como curvas. Se queda solo con lo
que gana tiempo sin acercarse demasiado al borde ni descolocar el coche.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .referencia import PilotoReferencia
from .simulador import CocheSimulado

# Con el 96 % del agarre teórico, el simulador da los tiempos y los límites del juego (comprobado con el
# Z4 GT3 en Red Bull Ring). Se entrena con algo menos, para no vivir en el límite.
# Lo elegido se comprueba también con agarre de sobra: tiene que valer en todo el margen.
AGARRE_AC, AGARRE, AGARRE_ALTO = 0.96, 0.93, 0.99
DT = 0.02
TRAS_M = 80.0            # salir más rápido de un tramo cuenta también en estos metros
DESVIO_MAX_M = 1.5       # de su línea
BORDE_M = 0.7            # del centro del coche al borde, salvo donde la línea de partida ya va más cerca
PERDIDO_M = 6.0
PRUEBAS = 24             # vueltas por ronda
SE_ESTANCA = 12          # rondas seguidas sin mejorar la vuelta antes de parar
MINIMO_S = 0.002         # lo que debe ganar un cambio para quedárselo
# Mutación típica, mínimo y máximo de v_entrada, v_apice, v_salida, frenada_g, lat_* (3) y gas. Las
# marchas y el tacto del volante no se tocan: el simulador no los reproduce tan bien.
PASO = np.array([0.012, 0.012, 0.012, 0.08, 0.25, 0.25, 0.25, 0.05])
MIN = np.array([0.7, 0.7, 0.7, 0.4, -3.0, -3.0, -3.0, 0.4])
MAX = np.array([1.25, 1.25, 1.25, 6.0, 3.0, 3.0, 3.0, 1.3])


def medir(pista, coche, ref, params, agarre=AGARRE):
    """Vuelta lanzada: (tiempo de cada tramo contando cómo sale, cuáles valen, tiempo de la vuelta)."""
    piloto, sim = PilotoReferencia(pista, coche, ref, params), CocheSimulado(pista, coche, agarre)
    n, L = ref.n_curvas, pista.largo
    # La línea de la IA pisa los pianos: ahí se admite salirse algo más, con dos ruedas siempre dentro.
    borde = np.clip(0.7 + np.maximum(ref.lateral - pista.der, -ref.lateral - pista.izq), -BORDE_M, 0.4)
    tiempos, bien, vuelta = np.full(n, np.inf), np.zeros(n, bool), 0.0
    perdido, sobra = True, 0.0
    for paso, k in enumerate((n - 1, *range(n))):       # el primero solo calienta
        if perdido:
            i = ref.corte_i[k]
            sim.colocar(ref.cortes[k], piloto.linea[i], 0.95 * min(piloto.perfil[i], ref.v[i]))
            piloto.reiniciar()
        vale, perdido, hecho, s = not perdido or not paso, False, sobra, ref.cortes[k] + sobra
        largo, t0 = (ref.cortes[(k + 1) % n] - ref.cortes[k]) % L or L, sim.t
        while hecho < largo and not perdido:
            e = sim.leer()
            o = piloto.decidir(e)
            i, lejos = o.extra["i"], abs(o.extra["lateral"] - piloto.linea[o.extra["i"]])
            hecho += (o.extra["s"] - s + L / 2) % L - L / 2
            s = o.extra["s"]
            vale &= lejos < DESVIO_MAX_M and o.extra["fuera"] < borde[i]
            perdido = lejos > PERDIDO_M or e.v < 1.0 and sim.t - t0 > 3
            sim.enviar(o)
            sim.avanzar(DT)
        antes, sobra = sobra, 0.0 if perdido else hecho - largo
        t = sim.t - t0 + (antes - sobra) / max(e.v, 1.0)
        if paso:
            vuelta += np.inf if perdido else t
            tiempos[k], bien[k] = t + TRAS_M / max(e.v, 1.0), vale and not perdido and abs(e.v_lat) < 0.09 * e.v
    return tiempos, bien, vuelta


def _preparar(*x):
    global _fijo
    _fijo = x
    if os.name == "nt":                                 # con poca prioridad: que se pueda usar el ordenador
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def _medir(params, agarre):
    return medir(*_fijo, params, agarre)


class Entreno:
    """Estado de la mejora. Por curva: lo mejor comprobado (params) y lo que está a prueba (reto)."""

    def __init__(self, ref, params, semilla=0):
        self.ref, self.azar, self.vueltas = ref, np.random.default_rng(semilla), 0
        self.params, self.reto = params.copy(), params.copy()
        self.escala, self.rumbo = np.ones(len(params)), np.zeros((len(params), len(PASO)))
        self.mejor, self.mejor_params = np.inf, None

    def proponer(self, n=PRUEBAS):
        """[(parámetros, agarre)]: lo actual; el reto con poco agarre y con mucho; y variantes, cada una con
        todas las curvas cambiadas."""
        salida, forma = [(self.params.copy(), AGARRE), (self.reto.copy(), AGARRE),
                         (self.reto.copy(), AGARRE_ALTO)], (len(self.params), len(PASO))
        for j in range(n - 3):
            p = (self.reto if j % 2 else self.params).copy()
            if not self.vueltas or np.isinf(self.mejor) and j % 3 == 0:
                cambio = np.zeros(forma)                # primero busca a qué ritmo vale cada curva
                cambio[:, :3] = p[:, :3] * (0.03 - 0.23 * j / n)
            elif j < n // 4:                            # insiste en lo que acaba de funcionar
                cambio = self.rumbo * self.azar.uniform(0.3, 1.5)
            else:
                cambio = self.azar.normal(size=forma) * (self.azar.random(forma) < 0.35) * PASO \
                    * self.escala[:, None]
            p[:, :len(PASO)] = np.clip(p[:, :len(PASO)] + cambio, MIN, MAX)
            salida.append((p, AGARRE))
        return salida

    def elegir(self, probados, medidas):
        """Da por bueno el reto en las curvas en que gana y vale con los dos agarres, y elige el siguiente.
        Devuelve si lo actual es la vuelta más rápida."""
        self.vueltas += len(probados)
        t, bien = np.array([m[0] for m in medidas]), np.array([m[1] for m in medidas])
        t[~bien] = np.inf
        record = bien[0].all() and medidas[0][2] < self.mejor - 0.005
        if record:
            self.mejor, self.mejor_params = medidas[0][2], self.params.copy()
        for k in range(len(self.params)):
            meta = t[0, k]
            if bien[2, k] and t[1, k] < meta - MINIMO_S:
                self.rumbo[k] = (self.reto[k] - self.params[k])[:len(PASO)]
                self.params[k], meta = self.reto[k], t[1, k]
                self.escala[k] = min(2.0, 1.3 * self.escala[k])
            else:
                self.rumbo[k] *= 0.5
                self.escala[k] = max(0.15, 0.93 * self.escala[k])
                if np.isinf(meta) and self.mejor_params is not None:
                    self.params[[k - 1, k]] = self.mejor_params[[k - 1, k]]      # vuelve a lo que valía
                elif np.isinf(meta):                    # aún no ha valido nunca: más despacio, y mejor preparada
                    self.params[k, :3] *= 0.985
                    self.params[k - 1, 2] *= 0.99
            j = 3 + int(np.argmin(t[3:, k]))
            self.reto[k] = probados[j][0][k] if t[j, k] < meta - MINIMO_S else self.params[k]
        return record


def entrenar(pista, coche, ref, params, minutos=10.0, guardar=lambda _: None, decir=print, procesos=None):
    """Entrena hasta que deja de mejorar o se acaba el tiempo. Devuelve el Entreno."""
    en, quieto, t0, antes, inicio = Entreno(ref, params), 0, time.time(), np.inf, None
    procesos = procesos or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(procesos, initializer=_preparar, initargs=(pista, coche, ref)) as pool:
        try:
            while quieto < SE_ESTANCA and time.time() - t0 < 60 * minutos:
                probados = en.proponer()
                if en.elegir(probados, list(pool.map(_medir, *zip(*probados)))):
                    inicio = inicio or en.mejor
                    guardar(en)
                if en.mejor < antes - 0.02:
                    antes, quieto = en.mejor, 0
                    decir(f"  {time.time() - t0:4.0f} s, {en.vueltas} vueltas: {en.mejor:.2f} s "
                          f"({en.mejor - inicio:+.2f})")
                elif en.mejor < np.inf:
                    quieto += 1
        except KeyboardInterrupt:
            decir("Detenido: se conserva el mejor resultado.")
    return en
