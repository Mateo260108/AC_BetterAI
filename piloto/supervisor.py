"""Detecta accidentes y mide vueltas."""

FUERA_S, LEJOS_M = 1.0, 4.0       # tiempo con el centro fuera de la pista; metros más allá del borde
PARADO_S, REVES_S = 4.0, 1.0
GRACIA_S = 6.0                    # tras tomar el coche
GOLPE = 80.0                      # m/s²: más de 8 g no se consigue frenando


class Supervisor:
    def __init__(self, pista):
        self.pista = pista
        self.empezar(0.0)

    def empezar(self, t):
        self.t0, self.desde = t, {}
        self.s = self.ant = None
        self.avance = 0.0       # metros desde el último paso por meta
        self.t_meta = None      # None = aún no ha pasado por meta

    def _dura(self, nombre, activo, t):
        if not activo:
            self.desde.pop(nombre, None)
            return 0.0
        return t - self.desde.setdefault(nombre, t)

    def accidente(self, e, p):
        """Lo que le ha pasado, o None. `p`: extra de la orden, con `i` y `fuera`."""
        ant, self.ant = self.ant, e
        fuera = self._dura("fuera", p["fuera"] > 0.5, e.t)
        parado = self._dura("parado", e.v < 1.5, e.t)
        reves = self._dura("reves", float(e.adelante @ self.pista.tangente[p["i"]]) < 0, e.t)
        if p["fuera"] > LEJOS_M:
            return "muy lejos de la pista"
        if ant is not None and 0 < e.t - ant.t < 0.2 and (ant.v - e.v) / (e.t - ant.t) > GOLPE:
            return "golpe"
        if e.t - self.t0 < GRACIA_S:
            return None
        return "fuera de pista" if fuera > FUERA_S else "parado" if parado > PARADO_S else \
            "en sentido contrario" if reves > REVES_S else None

    def vuelta(self, e, s):
        """Tiempo de la vuelta si acaba de completar una entera, o None."""
        L, antes = self.pista.largo, self.s
        self.s = s
        if antes is None:
            return None
        ds = (s - antes + L / 2) % L - L / 2
        self.avance += ds
        if ds <= 0 or s > antes:
            return None
        tiempo = e.t - self.t_meta if self.t_meta is not None and self.avance > 0.95 * L else None
        self.t_meta, self.avance = e.t, 0.0
        return tiempo
