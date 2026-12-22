"""Lectura de la línea de la IA (fast_lane.ai) y geometría de la pista."""
import math
import struct
from dataclasses import dataclass

import numpy as np

G = 9.81
PASO_M = 1.5             # separación entre puntos con la que se trabaja


def _suavizar(x, ancho):
    """Media ponderada (ventana de Hann) en circuito cerrado."""
    k = np.hanning(ancho + 2)[1:-1]
    k /= k.sum()
    m = ancho // 2
    return np.convolve(np.concatenate([x[-m:], x, x[:m]]), k, mode="valid")


@dataclass
class Proyeccion:
    i: int
    s: float           # metros desde la salida
    lateral: float     # metros respecto a la trazada, positivo a la derecha
    fuera: float       # metros más allá del borde (negativo = dentro)


class Pista:
    def __init__(self, xz, izq, der):
        """xz: puntos (n, 2) de un circuito cerrado; izq/der: distancia a cada borde."""
        self.xz = np.asarray(xz, float)
        self.izq, self.der = np.asarray(izq, float), np.asarray(der, float)
        self.n = len(self.xz)
        self.ds = np.linalg.norm(np.roll(self.xz, -1, 0) - self.xz, axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(self.ds)[:-1]])
        self.largo = float(self.ds.sum())
        d = np.roll(self.xz, -1, 0) - np.roll(self.xz, 1, 0)
        self.tangente = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.derecha = np.stack([-self.tangente[:, 1], self.tangente[:, 0]], 1)
        sx, sz = (_suavizar(self.xz[:, k], 15) for k in (0, 1))
        paso = self.largo / self.n
        d1 = [(np.roll(a, -1) - np.roll(a, 1)) / (2 * paso) for a in (sx, sz)]
        d2 = [(np.roll(a, -1) - 2 * a + np.roll(a, 1)) / paso**2 for a in (sx, sz)]
        # Positiva hacia la derecha.
        self.curvatura = _suavizar((d2[1] * d1[0] - d2[0] * d1[1])
                                   / (d1[0]**2 + d1[1]**2) ** 1.5, 9)

    @classmethod
    def desde_ai(cls, ruta):
        try:
            b = open(ruta, "rb").read()
        except FileNotFoundError:
            raise ValueError(f"No encuentro el circuito, o no tiene línea de IA: {ruta}") from None
        version, n = struct.unpack_from("<2i", b, 0)
        if version != 7:
            raise ValueError(f"La línea de IA de este circuito es de un formato que no sé leer (versión {version})")
        pts = np.frombuffer(b, "<f4", n * 5, 16).reshape(n, 5)
        o = 16 + 20 * n
        extra, = struct.unpack_from("<i", b, o)
        if extra != n:
            raise ValueError(f"fast_lane.ai incoherente: {n} puntos y {extra} detalles")
        det = np.frombuffer(b, "<f4", n * 18, o + 4).reshape(n, 18)
        xz, lados = pts[:, [0, 2]].astype(float), det[:, 5:7].astype(float)
        tramos = np.linalg.norm(np.roll(xz, -1, 0) - xz, axis=1)
        if tramos[-1] > 60:
            raise ValueError("Es un recorrido abierto: el piloto necesita un circuito cerrado")
        largo = tramos.sum()
        if abs(largo / n / PASO_M - 1) > 0.15:           # puntos demasiado juntos o separados
            s, u = np.concatenate([[0], np.cumsum(tramos)[:-1]]), np.arange(0, largo - 0.5, PASO_M)
            xz, lados = (np.stack([np.interp(u, s, x, period=largo) for x in m.T], 1) for m in (xz, lados))
        return cls(xz, *lados.T)

    def proyectar(self, pos, cerca=None):
        """Punto más próximo. Con `cerca` busca solo alrededor de ese índice."""
        if cerca is None:
            idx = np.arange(self.n)
        else:
            idx = (cerca + np.arange(-20, 41)) % self.n
        d = self.xz[idx] - pos
        d2 = np.einsum("ij,ij->i", d, d)
        k = int(np.argmin(d2))
        if cerca is not None and d2[k] > 30.0**2:
            return self.proyectar(pos)
        i = int(idx[k])
        r = np.asarray(pos) - self.xz[i]
        lat = float(r @ self.derecha[i])
        s = (self.s[i] + float(r @ self.tangente[i])) % self.largo
        fuera = lat - self.der[i] if lat > 0 else -lat - self.izq[i]
        return Proyeccion(i, s, lat, float(fuera))

    def indice(self, s):
        return int(np.searchsorted(self.s, s % self.largo, "right")) - 1

    def limitar(self, i, desvio, margen=1.3):
        """Recorta la separación de la trazada para no salir de la pista."""
        return min(max(0.0, self.der[i] - margen), max(-max(0.0, self.izq[i] - margen), desvio))

    def punto(self, s, desvio=0.0, margen=1.3):
        """Punto de la trazada, o `desvio` metros a su derecha sin salir de la pista."""
        s %= self.largo
        i = self.indice(s)
        f = (s - self.s[i]) / self.ds[i]
        x = self.xz[i] * (1 - f) + self.xz[(i + 1) % self.n] * f
        return x + self.limitar(i, desvio, margen) * self.derecha[i] if desvio else x

    def perfil_velocidad(self, coche, uso=1.0, frenada=1.0):
        """Velocidad (m/s) que permite la física del coche usando esa parte de su agarre y sus frenos:
        límite en cada curva, y pasadas de frenada y de aceleración."""
        tope, k = coche.maxima, np.abs(self.curvatura)
        v = np.minimum(tope, coche.en_curva(k, uso)).tolist()
        x = np.arange(0, tope + 2, 0.5)
        lat, fre, ace = ((f * y).tolist() for f, y in ((uso, coche.lateral(x)), (frenada, coche.frenada(x)),
                                                       (1.0, coche.acelera(x))))
        k, ds, n = k.tolist(), self.ds.tolist(), self.n

        def paso(w, i, a, m):
            j = int(2 * w)
            queda = math.sqrt(max(0.0, 1 - (w * w * k[i] / lat[j]) ** 2))
            return math.sqrt(max(1.0, w * w + 2 * a[j] * queda * ds[m]))
        for _ in range(2):  # dos vueltas: el circuito es cerrado
            for i in range(n - 1, -1, -1):
                v[i] = min(v[i], paso(v[(i + 1) % n], i, fre, i))
            for i in range(n):
                v[i] = min(v[i], paso(v[i - 1], i - 1, ace, i - 1))
        return np.array(v)
