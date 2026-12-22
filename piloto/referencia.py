"""Vuelta de referencia dividida en curvas con parámetros ajustables, y el piloto que la sigue."""
import json
import math

import numpy as np

from .control import DERIVA_MAX, Piloto
from .pista import G, _suavizar

# Parámetros de cada curva: factores de velocidad, frenada (g), desvío de la línea (m), factor sobre el
# gas, rpm para subir y tras reducir (partes del límite del motor), cuánto anticipa y cuánto gira el
# volante, y deriva máxima (grados) antes de soltar gas.
PARAMS = ("v_entrada", "v_apice", "v_salida", "frenada_g", "lat_entrada", "lat_apice", "lat_salida",
          "gas", "rpm_sube", "rpm_reduce", "mira", "giro", "deriva")
USO, USO_FRENO = 0.87, 0.85   # sin entrenar: partes del agarre lateral y de la frenada máximas
BORDE_M = 0.9                 # del centro del coche al borde, como mínimo
MARGEN_CORTE_M = 60, 120      # cada tramo empieza antes de la frenada; más si hay recta de sobra
TRAS_SALIDA_M = 90            # para que el coche ya vaya recto al juzgar la curva anterior
SALIDA_M = 60                 # distancia en la que se libera la velocidad tras la curva
CANALES = "v", "lateral", "gas", "freno", "tope"


class Referencia:
    def __init__(self, pista, v, lateral, gas, freno, tope=None):
        """Un valor por punto de la pista. tope: velocidad que admite cada punto por lo que gira."""
        self.pista = pista
        self.tope = np.full(pista.n, 1e3) if tope is None else tope
        self.canales = v, lateral, gas, freno, self.tope
        self.v = _suavizar(np.asarray(v, float), 7)
        self.lateral = _suavizar(np.asarray(lateral, float), 15)
        self.gas = np.clip(_suavizar(np.asarray(gas, float), 5), 0, 1)
        n, m = pista.n, pista.largo / pista.n
        levanta = np.asarray(gas) < 0.95
        ini = np.flatnonzero(levanta & ~np.roll(levanta, 1))
        fin = np.flatnonzero(~levanta & np.roll(levanta, 1))
        zonas = []
        for a in ini:
            b = fin[fin > a][0] if (fin > a).any() else fin[0] + n
            if zonas and (a - zonas[-1][1]) * m < 40 and \
                    self.v[a % n] < 1.08 * self.v[np.arange(*zonas[-1]) % n].min():
                zonas[-1] = zonas[-1][0], int(b)      # un golpe de gas no parte la curva en dos
            else:
                zonas.append((int(a), int(b)))
        zonas = [z for a, b in zonas for z in self._separar(a, b)]
        # Ignora levantar un instante o sin perder velocidad: no es una curva.
        zonas = [(a, b) for a, b in zonas if (b - a) * m > 30
                 and self.v[np.arange(a, b) % n].min() < 0.97 * self.v[a % n]]
        if not zonas:
            raise ValueError("Este coche hace todo el circuito a fondo: no hay ninguna curva que preparar")
        self.curvas = []
        for a, b in zonas:
            idx = np.arange(a, b)
            apice = int(idx[np.argmin(self.v[idx % n])])
            frena = idx[(np.asarray(freno)[idx % n] > 0.3) & (idx <= apice)]
            entrada = min(int(frena[-1]) + 1 if len(frena) else a, apice)
            self.curvas.append({"frena": a, "entrada": entrada, "apice": apice, "salida": b})
        self.n_curvas = len(self.curvas)
        self.cortes = []
        for k, c in enumerate(self.curvas):
            frena = float(pista.s[c["frena"] % n])
            hueco = (frena - float(pista.s[self.curvas[k - 1]["salida"] % n])) % pista.largo
            antes = np.clip(hueco - TRAS_SALIDA_M, *MARGEN_CORTE_M)
            self.cortes.append((frena - min(antes, 0.5 * hueco if self.n_curvas > 1 else antes)) % pista.largo)
        self.corte_i = [pista.indice(s) for s in self.cortes]
        i = np.arange(n)[:, None]      # curva a la que pertenece cada punto
        self.curva_de = np.argmin((i - np.array(self.corte_i)[None]) % n, 1)

    @classmethod
    def calculada(cls, pista, coche):
        """Por la línea de la IA del circuito, a la velocidad que permite la física del coche."""
        v = pista.perfil_velocidad(coche, USO, USO_FRENO)
        acel = (np.roll(v, -1) ** 2 - v**2) / (2 * pista.ds)
        gira = np.minimum(1.0, v**2 * np.abs(pista.curvatura) / coche.lateral(v))
        gas = np.where(acel > -0.3, np.where((gira > 0.5) & (acel < 0.8 * coche.acelera(v)),
                                             1 - 0.7 * gira**2, 1.0), 0.0)
        # La entrada empieza donde ya frena girando: desde ahí manda esta velocidad y no solo la frenada.
        return cls(pista, v, np.zeros(pista.n), gas, np.where((acel < -2.0) & (gira < 0.35), 0.8, 0.0),
                   np.minimum(1e3, coche.en_curva(np.abs(pista.curvatura), USO)))

    def _separar(self, a, b):
        """Divide en dos si entre medias recupera velocidad y vuelve a perderla: son dos curvas
        seguidas sin llegar a pisar a fondo."""
        v = self.v[np.arange(a, b) % self.pista.n]
        baja, alta = 0, 0            # punto más lento, y más rápido después de él
        for i in range(1, len(v)):
            if v[i] < v[baja] and v[alta] <= 1.08 * v[baja]:
                baja = alta = i
            elif v[i] > v[alta]:
                alta = i
            elif v[alta] > 1.08 * v[baja] and v[i] < 0.92 * v[alta]:
                return [(a, a + alta), *self._separar(a + alta, b)]
        return [(a, b)]

    def parametros(self, coche):
        """Los de partida."""
        frena = USO_FRENO * float(coche.frenada(0.7 * coche.maxima)) / G
        return np.tile([1, 1, 1, frena, 0, 0, 0, 1, coche.sube_rpm / coche.limite_rpm, 0.89, 1, 1, DERIVA_MAX],
                       (self.n_curvas, 1))

    def aplicar(self, params, vmax):
        """(línea, velocidad objetivo, aceleración pedida, gas de referencia) por punto."""
        n, pista = self.pista.n, self.pista
        v, linea = np.full(n, float(vmax)), self.lateral.copy()
        freno, gas, tope = np.empty(n), np.empty(n), self.tope.copy()
        for k, c in enumerate(self.curvas):
            q = params[k]
            fin = c["salida"] + round(SALIDA_M * n / pista.largo)
            zona = np.arange(c["entrada"], fin + 1)
            # Tras la curva libera la velocidad poco a poco: el gas entra progresivo, y más
            # tarde cuanto menor sea v_salida.
            f = np.interp(zona, [c["entrada"], c["apice"], c["salida"], fin],
                          [*q[:3], q[2] + SALIDA_M / 150])
            v[zona % n] = np.minimum(v[zona % n], self.v[zona % n] * f)
            a, b = self.corte_i[k], self.corte_i[(k + 1) % self.n_curvas]
            tramo = np.arange(a, b if b > a else b + n)
            freno[tramo % n] = q[3] * G
            gas[tramo % n] = np.minimum(1.0, self.gas[tramo % n] * q[7])
            base = a if c["entrada"] >= a else a - n
            puntos = [base, c["entrada"], c["apice"], c["salida"], tramo[-1]]
            linea[tramo % n] += np.interp(tramo, puntos, [0, *q[4:7], 0])
            tope[tramo % n] *= np.interp(tramo, puntos, [q[0], *q[:3], q[2]])
        linea = _suavizar(linea, 21)
        linea = np.clip(linea, np.minimum(BORDE_M - pista.izq, 0), np.maximum(pista.der - BORDE_M, 0))
        v, ds, tope = np.minimum(v, tope).tolist(), (2 * freno * pista.ds).tolist(), tope.tolist()
        for _ in range(2):                               # frenar a tiempo para lo que viene
            for i in range(n - 1, -1, -1):
                w = v[(i + 1) % n]                       # girando frena menos
                v[i] = min(v[i], math.sqrt(w * w + ds[i] * math.sqrt(max(0.05, 1 - 0.8 * (w / tope[i]) ** 4))))
        v = np.array(v)
        pide = (np.roll(v, -1) ** 2 - v**2) / (2 * pista.ds)
        return linea, v, np.where(v < vmax - 0.01, pide, 0.0), gas

    def guardar(self, carpeta, params, **datos):
        carpeta.mkdir(parents=True, exist_ok=True)
        np.savez(carpeta / "referencia.npz", **dict(zip(CANALES, self.canales)))
        (carpeta / "entreno.json").write_text(json.dumps(
            {**datos, "parametros": PARAMS, "curvas": np.round(params, 5).tolist()}, indent=1), encoding="utf-8")

    @classmethod
    def abrir(cls, pista, carpeta):
        """(referencia, parámetros, datos) de un entrenamiento guardado, o None."""
        if not (carpeta / "entreno.json").exists():
            return None
        d = json.loads((carpeta / "entreno.json").read_text(encoding="utf-8"))
        with np.load(carpeta / "referencia.npz") as z:
            ref = cls(pista, *(z[k] for k in CANALES))
        params = np.array(d["curvas"])
        if tuple(d["parametros"]) != PARAMS or len(params) != ref.n_curvas:
            raise ValueError(f"Lo entrenado en {carpeta.name} es de otra versión: entrena de nuevo")
        return ref, params, d


class PilotoReferencia(Piloto):
    """Sigue la referencia. Anticipa la frenada en vez de esperar a ir demasiado rápido."""

    def __init__(self, pista, coche, ref, params=None):
        super().__init__(pista, coche)
        self.ref, self.vmax = ref, 1.1 * coche.maxima
        self.usar(ref.parametros(coche) if params is None else params)

    def usar(self, params, ritmo=1.0):
        """ritmo: parte de la velocidad de cada curva, o de todas."""
        self.params = np.array(params, float)
        reales = self.params.copy()
        reales[:, :3] *= np.reshape(ritmo, (-1, 1))
        reales[:, 3] *= np.square(np.reshape(ritmo, -1))
        self.linea, self.perfil, self.acel, self.gas = self.ref.aplicar(reales, self.vmax * np.mean(ritmo))

    def _manejo(self, i):
        return self.params[self.ref.curva_de[i], 10:13]

    def decidir(self, e):
        o = super().decidir(e)
        o.extra["cambio"] = self.params[self.ref.curva_de[self.i], 8:10]
        return o

    def _gas_probado(self, e, p):
        """El gas de la referencia vale cerca de su línea, con sitio hasta el borde y a una velocidad
        parecida. Se retira poco a poco: ir 2 m abierto es normal."""
        confianza = min((e.v / float(self.ref.v[p.i]) - 0.75) / 0.1,
                        (3.5 - abs(p.lateral - self.linea[p.i])) / 1.5,
                        (-p.fuera - 0.1) / 0.4)
        return float(self.gas[p.i]) * min(1.0, max(0.0, confianza))

    def _pedales(self, e, meta, i):
        gas, freno = super()._pedales(e, meta, i)
        if gas > 0:            # parte del gas de la referencia en vez de esperar a ir lento
            gas = min(1.0, max(gas, float(self.gas[self.i]) + 0.4 * min(0.0, meta - e.v)))
        pide = float(self.acel[i]) / G
        if pide < -0.25 and meta - e.v < 1.0:
            freno = min(1.0, max(0.0, self.coche.pedal(-pide, e.v) + 0.20 * (e.v - meta)))
            gas = 0.0
        return gas, freno
