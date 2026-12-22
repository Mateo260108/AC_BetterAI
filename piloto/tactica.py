"""Pilotar con rivales: seguir sin tocar, adelantar, ir en paralelo dejando sitio y defender.

No cambia de línea por ver a alguien delante. En recta se pega a su rebufo y sale a un lado en el último
momento: con el morro a menos de medio coche de su trasera, o justo antes si llega con más velocidad.
Imagina los próximos segundos, con lo que ha visto que el otro frena en cada tramo, para no lanzarse sin
sitio o sin opciones. Si no puede entrar por dentro prueba la contratrazada: entra abierto, retrasa el
vértice y sale por dentro del otro. Cuanto más tiempo pierde detrás de alguien, más arriesga; un toque no
importa. El piloto rápido de debajo solo recibe otra línea y otra velocidad.
"""
import math

import numpy as np

from .perfiles import Perfil
from .pista import G
from .rivales import Visto

N = 520                 # puntos de pista que planifica (unos 790 m)
CADA = 5                # ticks de 50 Hz entre planes
DT, PASOS = 0.1, 130    # simulación interna: 13 s, para ver el final de la recta más larga
REBUFO, REBUFO_M = 0.22, 35.0     # parte de la resistencia que ahorra pegado, y dónde se acaba (medido)
BORDE_M = 0.8           # centro del coche a esta distancia del borde como mínimo


def tabla(f):
    """Función de la velocidad como lista, cada 0,5 m/s: consultarla es mucho más rápido."""
    return np.asarray(f(np.arange(0, 160, 0.5)), float).tolist()


def perfil_real(pista, v, acelera):
    """El perfil objetivo no cuenta lo que tarda en acelerar; este sí. `acelera`: tabla (m/s²)."""
    v, ds = v.tolist(), (2 * pista.ds).tolist()
    for _ in range(2):
        for i in range(pista.n):
            w = v[i - 1]
            v[i] = min(v[i], math.sqrt(max(1.0, w * w + acelera[int(2 * w)] * ds[i - 1])))
    return np.array(v)


class PilotoCarrera:
    """Misma interfaz que Piloto. `ver()` devuelve la lista de los demás coches."""

    def __init__(self, pista, c, base, ver, perfil=Perfil(), largo=4.6, ancho=2.0):
        """c: sección [carrera] de la configuración. base: PilotoReferencia. largo, ancho: de su coche."""
        self.pista, self.base, self.ver, self.c, self.perfil = pista, base, ver, c, perfil
        self.largo, self.ancho = largo, ancho
        coche = self.coche = base.coche
        self.acelera, self.frenada = tabla(coche.acelera), tabla(coche.frenada)
        self.traccion = tabla(lambda v: coche.traccion * coche.g(v))
        self.agarre = coche.mu_lat * G
        self.linea0, self.perfil0, self.acel0 = base.linea, base.perfil, base.acel
        self.cada, self.fase = CADA, 0      # ticks entre planes, y en cuál le toca
        self.gas0 = base.gas
        self.vreal = perfil_real(pista, self.perfil0, self.acelera)
        self.minimo = np.minimum(-(pista.izq - BORDE_M), self.linea0)
        self.maximo = np.maximum(pista.der - BORDE_M, self.linea0)
        self.paso = pista.largo / pista.n
        self.izq, self.der = self.minimo, self.maximo       # hasta dónde hay sitio en cada punto
        # Los bordes se le acercan en los vértices: por dónde tiene que ir ya para no salirse luego.
        c = np.cumsum(np.tile(0.7 * self.c["v_lateral"] * self.paso / np.maximum(self.vreal, 8.0), 2))
        m = np.minimum.accumulate((np.tile(self.maximo, 2) + c)[::-1])[::-1] - c
        self.maximo = np.maximum(m[:pista.n], self.linea0)
        m = np.maximum.accumulate((np.tile(self.minimo, 2) - c)[::-1])[::-1] + c
        self.minimo = np.minimum(m[:pista.n], self.linea0)
        # Por punto: próxima curva y metros hasta su frenada.
        frena = np.array([pista.s[c["frena"] % pista.n] for c in base.ref.curvas])
        d = (frena[None] - pista.s[:, None]) % pista.largo
        self.curva_sig, self.a_frenada = d.argmin(1), d.min(1)
        sale = np.array([pista.s[c["salida"] % pista.n] for c in base.ref.curvas])
        # Metros de recta desde la última curva; 0 mientras está en una.
        tras = ((pista.s[:, None] - sale[None]) % pista.largo).min(1)
        dentro = ((pista.s[:, None] - frena[None]) % pista.largo).min(1) < tras
        self.tras_curva = np.where(dentro, 0.0, tras)
        entra = np.array([pista.s[c["entrada"] % pista.n] for c in base.ref.curvas])
        d = (entra[None] - pista.s[:, None]) % pista.largo
        self.curva_entra, self.a_entrada = d.argmin(1), d.min(1)
        entre = lambda a, b: (pista.s[b % pista.n] - pista.s[a % pista.n]) % pista.largo
        cv = base.ref.curvas
        self.recta_tras = [entre(c["salida"], cv[(k + 1) % len(cv)]["frena"]) for k, c in enumerate(cv)]
        self.interior = [1 if pista.curvatura[c["apice"] % pista.n] > 0 else -1
                         for c in base.ref.curvas]
        self.contras = [self._contratrazada(k) for k in range(len(cv))]
        self.perdido_en = {}        # segundos perdidos tras otros, por curva, en toda la carrera
        self.reiniciar()

    def _contratrazada(self, k):
        """Entra abierto, hace el vértice más tarde y sale algo por dentro. Suave a propósito: cruzar de
        golpe gasta justo el agarre que hace falta para traccionar."""
        cv, n, c = self.base.ref.curvas[k], self.pista.n, self.c
        j = (np.arange(n) - cv["apice"] + n // 2) % n - n // 2
        en, sa = ((cv[x] - cv["apice"] + n // 2) % n - n // 2 for x in ("entrada", "salida"))
        m = 1 / self.paso
        tarde, abre, cierra = c["contra_retrasa_m"] * m, c["contra_abre_m"], c["contra_cierra_m"]
        d = np.interp(j, [en - 80 * m, en, 0, tarde, tarde + max(25 * m, sa), sa + tarde + 160 * m],
                      [0, -abre, -0.8 * abre, 0, cierra, 0])
        return np.clip(self.linea0 + self.interior[k] * d, self.minimo, self.maximo), sa + 40 * m

    @property
    def ganancia(self):
        return self.base.ganancia

    def reiniciar(self):
        self.base.reiniciar()
        self._libre()
        self.vistos, self.k, self.i = {}, 0, None
        self.modo, self.lado, self.objetivo = "libre", 0, None
        self.ataque = None          # (rival, lado, cuándo salió, tramo en el que irá a su altura)
        self.tope = math.inf        # velocidad máxima por el coche de delante
        self.gastado = None         # curva a la que llega la recta en la que ya lo ha intentado
        self.juntos = set()         # con quién va en paralelo
        self.contra = None          # (curva, rival) de la contratrazada en marcha
        # Medidor: segundos perdidos detrás de cada coche, y en qué curvas. De ahí sale el riesgo.
        self.perdido, self.apuro = {}, 0.0
        self.suelto = 0.95          # su ritmo cuando nadie le frena
        self.empuje, self.v_ant = 1.0, None    # aceleración real en recta frente a la de `acelera`
        self.defendida = None       # curva en la que ya ha hecho su único movimiento
        self.ocupado = False        # la línea actual no es la de siempre
        self.ritmo, self.t = 1.0, None      # el propio, frente al piloto rápido

    def _libre(self):
        self.base.linea, self.base.perfil, self.base.acel = self.linea0, self.perfil0, self.acel0
        self.base.gas = self.gas0

    # --- cada tick ---
    def decidir(self, e):
        p = self.pista.proyectar(e.pos, self.i)
        if self.i is None and abs(p.lateral - self.linea0[p.i]) > 0.5:
            self.base.linea = np.full(self.pista.n, p.lateral)     # parte de donde está
            self.ocupado = True
        self.i = p.i
        x = min(1.05, e.v / max(5.0, float(self.vreal[p.i])))
        if self.t is None or not 0 <= e.t - self.t < 0.5:
            self.ritmo = x
        else:
            self.ritmo += (e.t - self.t) / 0.6 * (x - self.ritmo)
        dt = 0.0 if self.t is None else e.t - self.t
        self.t = e.t
        self._mirar(e, p)
        self._medir(e, p, x, dt)
        if self.k == 0 or (self.k + self.fase) % self.cada == 0:
            self._planear(e, p)
        self.k += 1
        o = self.base.decidir(e)
        self._no_abrirse(e, p, o)
        self._distancia(e, p, o)
        cerca = min(self.rivales, key=lambda r: abs(r.ds), default=None)
        o.extra.update(modo=self.modo, riv_ds=cerca.ds if cerca else np.nan,
                       riv_lat=cerca.lat if cerca else np.nan, riv_v=cerca.v if cerca else np.nan)
        return o

    def _mirar(self, e, p):
        vistos = {}
        for r in self.ver():
            v = self.vistos.get(r.id) or Visto(self.pista, self.vreal)
            vistos[r.id] = v.actualizar(r, p.s, e.t)
        self.vistos = vistos
        # Los que están muy fuera de la pista no estorban.
        self.rivales = [v for v in vistos.values() if abs(v.ds) < 250 and v.fuera < 2.5]

    def _medir(self, e, p, x, dt):
        """Cuánto tiempo pierde por el coche que lleva delante, frente a lo que haría él solo."""
        if not 0 < dt < 0.5:
            self.v_ant = None
            return
        frenado = e.v > self.tope - 2.0
        if self.v_ant is not None and e.v > 45 and e.gas > 0.97 and self.tras_curva[p.i] > 100:
            a = min(1.2, max(0.5, (e.v - self.v_ant) / dt / self.acelera[int(2 * e.v)]))
            self.empuje += dt / 4 * (a - self.empuje)
        self.v_ant = e.v if e.gas > 0.97 else None
        # Su ritmo cuando va solo se aprende yendo solo: detrás de otro se acostumbraría a ir lento.
        solo = not any(-8 < r.ds < self.c["solo_m"] for r in self.rivales)
        if solo and not frenado and not self.ocupado:
            self.suelto += dt / 8 * (min(1.03, max(0.85, x)) - self.suelto)
        r = min((r for r in self.rivales if 0 < r.ds < self.c["mide_m"]), key=lambda r: r.ds, default=None)
        for k in self.perdido:                   # lo que perdió con otros se le va olvidando
            if r is None or k != r.id:
                self.perdido[k] *= 1 - dt / self.c["olvida_s"]
        if r is not None:
            pierde = dt * max(0.0, 1 - x / self.suelto)
            self.perdido[r.id] = self.perdido.get(r.id, 0.0) + pierde
            k = int(self.curva_entra[p.i])
            self.perdido_en[k] = self.perdido_en.get(k, 0.0) + pierde
        pierde = 0.0 if r is None else self.perdido.get(r.id, 0.0)
        self.apuro = min(1.0, max(0.0, (pierde - self.perfil.paciencia * self.c["paciencia_s"])
                                  / self.c["apuro_s"]))

    def _riesgo(self, nombre):
        """Valor de un parámetro [tranquilo, apurado] según su agresividad y el tiempo que lleva perdido."""
        a, b = self.c[nombre]
        r = self.perfil.riesgo
        return a + (b - a) * (r + (1 - r) * self.apuro)

    def _distancia(self, e, p, o):
        """Limita la velocidad para poder frenar si frena el de delante."""
        c, tope, frena = self.c, math.inf, self.frenada[int(2 * e.v)]
        for r in self.rivales:
            if r.ds <= 0:
                continue
            ancho = (r.ancho + self.ancho) / 2 + 0.1
            hueco = r.ds - (r.largo + self.largo) / 2
            if hueco < 0:            # emparejados: un roce no importa, solo cede si se le echa encima
                ancho -= 0.4
            ahora = abs(p.lateral - r.lat)
            luego = abs(float(self.base.linea[r.i]) - r.lat - 0.3 * r.v_lat)
            if ahora >= ancho and luego >= ancho:
                continue
            cierra = e.v - r.v
            if self.modo in ("adelantar", "contra") and cierra > 0 and hueco > 0:
                # Lo que cuenta es estar apartado donde lo alcance, que es más adelante.
                d = max(r.ds, min(e.v * hueco / cierra, 150.0))
                k = (p.i + int(d / self.paso)) % self.pista.n
                suya = self.linea0[k] + (r.lat - self.linea0[r.i]) * math.exp(-(d - r.ds) / 80)
                luego = abs(float(self.base.linea[k]) - suya)
            if luego >= ancho and hueco > 0:
                # Ya se está apartando: basta con que le dé tiempo antes de llegar.
                if cierra <= 0 or hueco / cierra > (ancho - ahora) / c["v_lateral"] + 0.4:
                    continue
            if hueco < 0:            # se solapan y no hay sitio: cede
                tope = min(tope, r.v - 2.0)
                continue
            if self._recta_libre(p.i, e.v):
                # Nadie frena en plena recta: puede pegarse para coger el rebufo.
                libre = hueco - self._riesgo("pegado_m")
                tope = min(tope, r.v + (math.sqrt(0.7 * frena * libre) if libre > 0 else 1.5 * libre))
                continue
            b, tau = c["frenada"] * frena, self._riesgo("reaccion_s")
            libre = max(0.0, hueco - c["distancia_min_m"])
            tope = min(tope, -b * tau + math.sqrt((b * tau) ** 2 + 2 * b * libre + r.v ** 2))
        self.tope = tope
        if e.v > tope:
            o.gas = 0.0
            pide = (e.v - tope) / 0.25 / G
            gira = min(1.0, abs(self.base.giro) * e.v / (0.85 * self.agarre))
            o.freno = max(o.freno, self.coche.pedal(pide, e.v)
                          * math.sqrt(1 - 0.7 * gira ** 2))
        elif e.v > tope - 1.0:
            o.gas = min(o.gas, 0.4 + 0.6 * (tope - e.v))

    def _no_abrirse(self, e, p, o):
        """Fuera de su línea de siempre, si en plena curva se va más abierto de lo planeado, levanta:
        insistir con el gas es lo que acaba sacando a alguien de la pista."""
        giro = float(self.base.giro)
        if not self.ocupado or abs(giro) * e.v < 0.5 * G:
            return
        abierto = (float(self.base.linea[p.i]) - p.lateral) * math.copysign(1.0, giro)
        o.gas *= min(1.0, max(0.0, 1 - (abierto - self.c["abierto_m"]) / 0.8))

    def _recta_libre(self, i, v):
        """En recta y sin una frenada inminente."""
        return self.tras_curva[i] > 0 and self.a_frenada[i] > self._riesgo("ultimo_s") * v

    # --- planes ---
    def _trazar(self, i0, v, objetivo, uso):
        """Línea que va hacia `objetivo` sin volantazos, y velocidad a la que se puede recorrer con ese uso del agarre."""
        c, idx = self.c, (i0 + np.arange(N)) % self.pista.n
        # Separación de su línea: cambia con velocidad y aceleración laterales limitadas, y sigue
        # desde el movimiento que ya llevaba el plan anterior.
        ant = self.base.linea - self.linea0
        meta = (objetivo - self.linea0[idx]).tolist()
        y = float(ant[i0])
        vy = (float(ant[(i0 + 1) % self.pista.n]) - y) / self.paso * max(v, 8.0)
        sep = np.empty(N)
        rapidez = np.maximum(self.vreal[idx], 8.0)
        rapidez[:40] = max(v, 8.0)
        for j, w in enumerate(rapidez.tolist()):
            sep[j] = y
            dt, falta = self.paso / w, meta[j] - y
            # Rapidez con la que aún puede pararse justo en el objetivo.
            quiere = math.copysign(min(c["v_lateral"], math.sqrt(1.6 * c["acel_lateral"] * abs(falta)),
                                       abs(falta) / dt), falta)
            quiere += (meta[min(j + 1, N - 1)] - meta[j]) / dt      # y acompaña si se mueve
            tope = c["acel_lateral"] * dt
            vy += min(tope, max(-tope, quiere - vy))
            y += vy * dt
        lat = self.linea0[idx] + sep
        q = self.pista.xz[idx] + lat[:, None] * self.pista.derecha[idx]
        d1 = np.gradient(q, self.paso, axis=0)
        d2 = np.gradient(d1, self.paso, axis=0)
        curva = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
        curva = np.convolve(np.pad(curva, 4, "edge"), np.full(9, 1 / 9), "valid")
        vel = self.perfil0[idx].copy()
        # Fuera de su línea, y un poco después de volver a ella, manda el agarre prudente.
        aparte = np.abs(lat - self.linea0[idx]) > 0.3
        aparte = np.convolve(aparte, np.ones(20), "full")[:N] > 0
        vel[aparte] = np.minimum(vel[aparte], self.coche.en_curva(curva[aparte], uso))
        b, vel = 2 * self.c["frenada"] * self.paso, vel.tolist()
        for j in range(N - 2, -1, -1):
            w = vel[j + 1]
            vel[j] = min(vel[j], math.sqrt(w * w + b * self.frenada[int(2 * w)]))
        return idx, lat, np.array(vel), curva / self.agarre      # lo último, el agarre que gasta girando, por (m/s)²

    def _linea_de(self, idx, r):
        """Por dónde irá el rival. Un coche solo vuelve a la trazada rápida; en paralelo, se supone que
        respeta su lado."""
        if abs(r.ds) < r.largo + 2:
            return np.full(N, r.lat)
        lejos = np.maximum(0.0, np.arange(N) * self.paso - max(0.0, r.ds))
        return self.linea0[idx] + (r.lat - self.linea0[r.i]) * np.exp(-lejos / 80)

    def _limite(self, idx, r, lado, sep, lejos=()):
        """Hasta dónde puede arrimarse a `r` pasando por su lado `lado`, y dónde es la pista la que
        obliga a moverse. `lejos`: los coches que hay al otro lado de `r`, del más lejano al más cercano."""
        limite, empuja = None, np.zeros(N, bool)
        for x in (*lejos, r):
            # Si por su lado se le acaba la pista (el vértice), habrá que dejarle ese sitio.
            libre = self._linea_de(idx, x)
            lat = np.clip(libre, self.minimo[idx], self.maximo[idx])
            if limite is not None:              # y si tiene otro coche ahí, sitio para los dos
                lat = np.maximum(lat, limite) if lado > 0 else np.minimum(lat, limite)
            empuja |= lado * (lat - libre) > 0.1
            limite = lat + lado * ((x.ancho + self.ancho) / 2 + (sep if x is r else 0.2))
        return limite, empuja

    def _con_tiempo(self, idx, obj, lado):
        """Empieza a dejar el sitio antes de que haga falta: en el vértice ya sería tarde."""
        c = np.cumsum(0.6 * self.c["v_lateral"] * self.paso / np.maximum(self.vreal[idx], 8.0))
        return -lado * (np.minimum.accumulate((c - lado * obj)[::-1])[::-1] - c)

    def _carril(self, idx, r, lado, extra=0.0, sep=None, lejos=()):
        """Línea que deja libre al rival por el lado `lado` (+1 = pasar por su derecha).
        Devuelve también cuánta pista falta en cada punto (positivo = no cabe)."""
        sep = (self.c["separacion_m"] if sep is None else sep) + extra
        pide, _ = self._limite(idx, r, lado, sep, lejos)
        if lado > 0:
            falta = pide - self.der[idx]
            obj = np.minimum(np.maximum(self.linea0[idx], pide), self.maximo[idx])
        else:
            falta = self.izq[idx] - pide
            obj = np.maximum(np.minimum(self.linea0[idx], pide), self.minimo[idx])
        return self._con_tiempo(idx, obj, lado), falta

    def _entre_dos(self, idx, izq, der, sep):
        """Con un coche a cada lado: por el centro del hueco, y si el vértice echa a uno encima,
        cede hacia el otro, que tiene sitio para abrirse."""
        a, pega_a = self._limite(idx, izq[-1], 1, sep, izq[:-1])
        b, pega_b = self._limite(idx, der[-1], -1, sep, der[:-1])
        a, b = self._con_tiempo(idx, a, 1), self._con_tiempo(idx, b, -1)
        pega_a = np.logical_or.accumulate(pega_a[::-1])[::-1]       # también al acercarse
        pega_b = np.logical_or.accumulate(pega_b[::-1])[::-1]
        # El otro tarda en abrirse: mientras, no se le echa encima.
        t = np.cumsum(self.paso / np.maximum(self.vreal[idx], 8.0))
        cede = sep + 0.6 * self.c["v_lateral"] * np.maximum(0.0, t - 0.3)
        obj = (a + b) / 2
        obj = np.where(pega_b & ~pega_a, np.maximum(np.minimum(obj, b), np.minimum(obj, a - cede)), obj)
        obj = np.where(pega_a & ~pega_b, np.minimum(np.maximum(obj, a), np.maximum(obj, b + cede)), obj)
        return np.clip(obj, self.minimo[idx], self.maximo[idx])

    def _imaginar(self, v, plan, rivales):
        """Avance propio en unos segundos con ese plan; tramo (en puntos) en el que estaría junto
        al primer rival, None si no llega a rebasarlo; y ventaja que le lleva el rival (m) al
        empezar a girar en la próxima curva, None si no llega a ella."""
        idx, lat, vel, gasto = plan
        s, otros = 0.0, []
        for r in rivales:
            suya = self._linea_de(idx, r)
            # Quien toma la curva fuera de su línea, por dentro, la hace más despacio y sale peor.
            peor = 1 - self.c["fuera_de_linea"] * np.abs(suya - self.linea0[idx]) * (self.tras_curva[idx] <= 0)
            otros.append([r.ds, r.v, r, suya, self.vreal[idx] * r.ritmo_en(idx) * peor])
        junto_de, junto_a, en_curva = None, None, None
        giro, tau = self.a_entrada[self.i], self._riesgo("reaccion_s")
        for _ in range(PASOS):
            j = min(N - 1, int(s / self.paso))
            meta = float(vel[j])
            for o in otros:
                k = min(N - 1, max(0, int(o[0] / self.paso)))
                w = float(o[4][k])
                o[1] += max(-self.frenada[int(2 * o[1])] * DT, min(self.traccion[0] * DT, w - o[1]))
                largo = (o[2].largo + self.largo) / 2
                hueco = o[0] - s - largo
                junto = abs(lat[k] - o[3][k]) \
                    < (o[2].ancho + self.ancho) / 2 + 0.2
                if junto and hueco > -largo:
                    if hueco < 0.5:              # pegado detrás: no puede atravesarlo
                        v, s = min(v, o[1]), min(s, o[0] - largo - 0.5)
                    meta = min(meta, math.sqrt(o[1] ** 2 + 1.4 * self.frenada[int(2 * o[1])]
                                               * max(0.0, hueco - tau * o[1])))
                o[0] += o[1] * DT
            estela = otros[0][0] - s
            tira = REBUFO * max(0.0, 1 - estela / REBUFO_M) if estela > 0 else 0.0
            q = int(2 * v)
            tira = (self.empuje if v > 45 else 1.0) * self.acelera[q] + tira * self.coche.resistencia * v * v
            gira = min(1.0, v * v * float(gasto[j]))         # girando no puede acelerar a fondo
            tira = min(tira, self.traccion[q] * math.sqrt(1 - gira * gira))
            v = max(0.0, v + max(-self.c["frenada"] * self.frenada[q] * DT, min(tira * DT, meta - v)))
            s += v * DT
            delta = otros[0][0] - s
            if en_curva is None and s >= giro:
                en_curva = delta
            if junto_de is None and delta < otros[0][2].largo + 4:
                junto_de = int(s / self.paso)
            if junto_a is None and delta < -otros[0][2].largo - 1:
                junto_a = int(s / self.paso)
        return s, None if junto_a is None else (junto_de, junto_a), (junto_de, en_curva)

    def _planear(self, e, p):
        c, v, i0 = self.c, e.v, p.i
        idx = (i0 + np.arange(N)) % self.pista.n
        # En paralelo desde que el morro de uno llega a la trasera del otro, no antes: que alguien se
        # asome desde lejos no le mueve de su línea. Tras pasar, no cierra hasta dejar un coche de hueco.
        al_lado = [r for r in self.rivales if abs(p.lateral - r.lat) > 1.4
                   and -(r.largo + self.largo) / 2 - (c["cerrar_m"] if r.id in self.juntos else
                                               1.0 + c["espejo_s"] * max(0.0, r.v - v)) < r.ds
                   < (r.largo + self.largo) / 2 + 1.0]
        self.juntos = {r.id for r in al_lado}
        delante = sorted((r for r in self.rivales if r.ds > 0 and r not in al_lado),
                         key=lambda r: r.ds)
        plan, modo, lado = None, "libre", 0
        if al_lado:
            # En paralelo: cada uno por su lado hasta que uno quede claramente delante.
            izq = sorted((x for x in al_lado if x.lat < p.lateral), key=lambda x: x.lat)
            der = sorted((x for x in al_lado if x.lat >= p.lateral), key=lambda x: -x.lat)
            r = min((x[-1] for x in (izq, der) if x), key=lambda x: abs(p.lateral - x.lat))
            lado = 1 if p.lateral > r.lat else -1
            # Si el hueco real se ha estrechado, pide más.
            sep = c["separacion_recta_m"] if self._recta_libre(i0, v) else c["separacion_m"]
            falta = (r.ancho + self.ancho) / 2 + sep - abs(p.lateral - r.lat)
            obj, _ = self._carril(idx, r, lado, min(0.4, max(0.0, falta)), sep,
                                  (izq if lado > 0 else der)[:-1])
            # Mantiene su carril: si el otro se abre, no se arrima detrás de él.
            y = float(self.base.linea[i0]) - lado * c["arrima_ms"] * np.arange(N) * self.paso / max(v, 10.0)
            obj = np.clip(np.maximum(obj, y) if lado > 0 else np.minimum(obj, y),
                          self.minimo[idx], self.maximo[idx])
            if izq and der:
                obj = self._entre_dos(idx, izq, der, sep)
            plan, modo = self._trazar(i0, v, obj, c["agarre_paralelo"]), "paralelo"
            k = int(self.curva_entra[i0])
            if self.contra or len(al_lado) == 1 and r.ds > 1.0 and lado != self.interior[k] \
                    and k != self.curva_sig[i0]:
                # Se le ha metido por dentro y le gana la posición: le deja pasar y le cruza por detrás.
                contra = self._contra(i0, v, r, plan, idx)
                if contra is not None:
                    plan, modo = contra, "contra"
        elif delante and delante[0].ds < max(c["mira_m"], 4.0 * (v - delante[0].v)):
            plan, modo, lado = self._seguir_o_atacar(e, p, delante, idx)
        else:
            obj = self._defensa(p, v)
            if obj is not None:
                plan, modo = self._trazar(i0, v, obj[idx], c["agarre"]), "defender"
        if plan is None and self.ocupado:        # vuelve a su línea poco a poco
            plan = self._trazar(i0, v, self.linea0[idx], c["agarre"])
        if modo not in ("adelantar", "paralelo"):
            self.ataque = None
        if modo != "contra":
            self.contra = None
        self.modo, self.lado = modo, lado
        self._aplicar(plan)

    def _contra(self, i0, v, r, normal, idx):
        """Plan de contratrazada para la curva que llega (o la que ya está haciendo así), o None."""
        n = self.pista.n
        if self.contra:
            k, quien = self.contra
            linea, fin = self.contras[k]
            j = (i0 - self.base.ref.curvas[k]["apice"] + n // 2) % n - n // 2
            if quien != r.id or j > fin or r.ds > 25:
                return None
            return self._trazar(i0, v, linea[idx], self.c["agarre_paralelo"])
        k = int(self.curva_entra[i0])
        if self.recta_tras[k] < self.c["contra_recta_m"]:
            return None                          # sin recta detrás no sirve de nada salir mejor
        q = self._trazar(i0, v, self.contras[k][0][idx], self.c["agarre_paralelo"])
        if self._imaginar(v, q, [r])[0] < self._imaginar(v, normal, [r])[0] + self._riesgo("contra_gana_m"):
            return None
        self.contra = k, r.id
        return q

    def _seguir_o_atacar(self, e, p, delante, idx):
        c, v, i0, r = self.c, e.v, p.i, delante[0]
        hueco, cierra = r.ds - (r.largo + self.largo) / 2, v - r.v
        recta = int(self.curva_entra[i0])
        en_recta = self.tras_curva[i0] > (0.0 if self.contra else 15.0)
        gira = int(self.a_entrada[i0] / self.paso)
        frenando = recta != self.curva_sig[i0]              # ya ha pasado la frenada y aún no gira
        # Que frene antes que él no lo hace lento: cuenta su ritmo para el sitio en el que está.
        averiado = r.ritmo < c["averiado"] * min(1.0, self.ritmo) and cierra > 0
        sep = c["separacion_recta_m"] if en_recta else None
        if self.gastado is not None and (self.gastado != recta or self.apuro > 0.5):
            self.gastado = None                  # otra recta, o ya no está para esperar
        if self.ataque and self.ataque[0] == r.id:
            # Ya ha salido: sigue por su lado hasta pasar, o hasta que esté claro que no llega.
            _, lado, t0, junto = self.ataque
            sin_opcion = hueco > 0.5 and (not (en_recta or frenando or averiado)
                                          or e.t - t0 > 1.0 and cierra < -0.5 - self.apuro)
            if not sin_opcion:
                obj, falta = self._carril(idx, r, lado, sep=sep)
                # El sitio hace falta donde vaya a su altura, ni antes ni después.
                de, a = ((x - i0) % self.pista.n for x in junto)
                if a >= N or falta[de if de < a else 0:a + 1].max(initial=-1.0) <= 0.3:
                    return self._trazar(i0, v, obj, c["agarre_paralelo"]), "adelantar", lado
            self.gastado = self.recta_ataque     # la recta que gasta es la que usó, no la siguiente
        normal = self._trazar(i0, v, self.linea0[idx], c["agarre"])
        if self.contra:
            q = self._contra(i0, v, r, normal, idx)
            if q is not None:
                return q, "contra", 0
            self.contra = None
        if not (averiado or en_recta or frenando):
            return normal, "seguir", 0
        q = None
        if averiado or self.gastado != recta:
            q = self._atacar(e, p, delante, idx, normal, hueco, cierra, en_recta, gira, averiado, sep)
        if q is None and hueco < c["contra_hueco_m"] and (frenando or self.a_frenada[i0] < 0.5 * v):
            x = self._contra(i0, v, r, normal, idx)
            if x is not None:
                return x, "contra", 0
        return q or (normal, "seguir", 0)

    def _atacar(self, e, p, delante, idx, normal, hueco, cierra, en_recta, gira, averiado, sep):
        c, v, i0, r = self.c, e.v, p.i, delante[0]
        # Espera a rebufo hasta el último momento: el que necesita para apartarse antes de tocarlo.
        ancho = (r.ancho + self.ancho) / 2 + 0.1
        aparta = max(0.0, ancho - abs(p.lateral - r.lat)) / c["v_lateral"] + c["v_lateral"] / c["acel_lateral"]
        # Si ya va levantando para no tocarlo, es más rápido aunque ahora le iguale la velocidad.
        retenido = v > self.tope - 1.0 and cierra > -0.5
        llega = (cierra > c["salir_ventaja_ms"] or retenido) and hueco < cierra * aparta + 1.5
        morro = hueco < self._riesgo("morro_m") and cierra > -0.5
        frenada = self.a_frenada[i0] < self._riesgo("ultimo_s") * v or not en_recta
        if not (llega or morro or averiado or frenada and hueco < self._riesgo("ultimo_m") and cierra > -1.0):
            return None
        interior = self.interior[int(self.curva_entra[i0])]
        avance, _, _ = self._imaginar(v, normal, delante[:3])
        opciones = []
        for x in (interior, -interior):
            obj, falta = self._carril(idx, r, x, sep=sep)
            q = self._trazar(i0, v, obj, c["agarre_paralelo"])
            s, tramo, (de, en_curva) = self._imaginar(v, q, delante[:3])
            pierde, clase = self._riesgo("pierde_m"), 2      # lo mejor, completarlo en la recta
            if tramo is None or tramo[1] > gira:
                # Si no, vale llegar a su lado, por dentro, antes de girar. El vértice es entonces suyo,
                # y el otro también pierde tiempo dejándole sitio.
                if frenada and x == interior and de is not None and en_curva is not None \
                        and en_curva <= self._riesgo("al_lado_en_curva_m"):
                    tramo, pierde, clase = (de, max(de, gira)), self._riesgo("pierde_dentro_m"), 1
                elif tramo is None:
                    continue
                else:
                    clase = 0
            if falta[tramo[0]:tramo[1] + 1].max(initial=-1.0) > 0 or s < avance - pierde:
                continue                         # no cabe, o hay otro coche que lo frenaría
            # Si ya asoma por un lado (sale de una contratrazada), mejor por ahí.
            s += 3.0 * ((p.lateral - r.lat) * x > 1.0)
            opciones.append((clase, s, x, q, tramo))
        if not opciones:
            return None
        _, _, x, q, tramo = max(opciones, key=lambda o: o[:2])
        self.ataque = r.id, x, e.t, (i0 + tramo[0], i0 + tramo[1])
        self.recta_ataque = int(self.curva_entra[i0])
        return q, "adelantar", x

    def _aplicar(self, plan):
        if plan is None or np.abs(plan[1] - self.linea0[plan[0]]).max() < 0.05:
            self._libre()
            self.ocupado = False
            return
        idx, lat, vel, _ = plan
        linea, perfil, acel = self.linea0.copy(), self.perfil0.copy(), self.acel0.copy()
        linea[idx] = lat
        # El gas de la referencia solo está probado en su línea.
        self.base.gas = self.gas0 * np.clip(1.5 - np.abs(linea - self.linea0), 0.0, 1.0)
        perfil[idx] = vel
        pide = np.diff(vel ** 2) / (2 * self.paso)
        acel[idx[:-1]] = np.where(vel[:-1] < self.perfil0.max() - 0.01, pide, 0.0)
        self.base.linea, self.base.perfil, self.base.acel = linea, perfil, acel
        self.ocupado = True

    def _defensa(self, p, v):
        """Tapa el interior de la próxima curva: un solo movimiento, pronto y sin encerrar."""
        c, k = self.c, int(self.curva_sig[p.i])
        if self.modo == "defender" and self.defendida == k:
            return self.objetivo
        if self.defendida != k:
            self.defendida = None    # curva nueva: vuelve a tener su movimiento
        if self.a_frenada[p.i] > c["defensa_max_m"] or self.a_frenada[p.i] < c["defensa_min_m"] \
                or self.tras_curva[p.i] < 40.0:
            return None      # demasiado pronto, ya frenando o aún saliendo de otra curva
        detras = [r for r in self.rivales if r.ds < 0]
        if not detras or self.defendida == k:
            return None
        r = max(detras, key=lambda r: r.ds)
        hueco = -r.ds - (r.largo + self.largo) / 2
        # Solo defiende de quien puede atacar: tan rápido como él y cerca al llegar a la frenada.
        llega = hueco - (r.v - v) * self.a_frenada[p.i] / max(v, 10.0)
        amenaza = 3.0 < hueco < c["defensa_hueco_m"] * self.perfil.defensa and llega < c["defensa_llega_m"] \
            and r.ritmo > self.ritmo - 0.02
        dentro = self.interior[k]
        ya_mete = (r.lat - p.lateral) * dentro > 1.2 and hueco < 8.0
        if not amenaza or ya_mete:
            return None
        cv, n = self.base.ref.curvas[k], self.pista.n
        borde = self.pista.der if dentro > 0 else -self.pista.izq
        obj = self.linea0.copy()
        # Deja menos de un coche por dentro hasta la entrada y luego vuelve a su línea.
        zona = np.arange(cv["frena"] - round(c["defensa_max_m"] / self.paso), cv["entrada"]) % n
        dent = borde[zona] - dentro * c["defensa_borde_m"]
        obj[zona] = np.maximum(obj[zona], dent) if dentro > 0 else np.minimum(obj[zona], dent)
        self.defendida, self.objetivo = k, obj
        return obj
