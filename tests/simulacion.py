"""Carreras de mentira para las pruebas: varios coches simulados, y un doble del juego con su app."""
import math

import numpy as np

from piloto.canales import VERSION_APP, Mandos
from piloto.estado import Orden
from piloto.pista import G
from piloto.rivales import Rival
from piloto.simulador import CocheSimulado

REBUFO_AC = 0.22         # medido: ahorra un 11 % de resistencia a 15-20 m, un 5 % a 20-30 m y nada desde 35 m


class RivalSimulado:
    """Rival sencillo: recorre la pista a una fracción del ritmo rápido y no atropella a nadie."""

    def __init__(self, pista, vreal, s0, ritmo=0.9, lateral=0.0, v0=None, margen_s=0.25):
        self.margen_s = margen_s        # tiempo que deja con el de delante
        self.pista, self.vreal, self.s, self.ritmo, self.lateral = pista, vreal, s0 % pista.largo, ritmo, lateral
        self.lat = lateral
        self.v = float(vreal[pista.indice(s0)]) * ritmo if v0 is None else v0

    def avanzar(self, h, otros):
        L = self.pista.largo
        meta = self.ritmo * float(self.vreal[self.pista.indice(self.s + 0.1 * self.v)])
        for s, lat, v in otros:
            hueco = (s - self.s) % L - 4.6
            if hueco < 60 and abs(lat - self.lat) < 2.2:
                meta = min(meta, max(0.0, v + (hueco - self.margen_s * self.v) * 1.2))
        self.v = max(0.0, self.v + max(-1.9 * G * h, min(0.6 * G * h, meta - self.v)))
        self.s = (self.s + self.v * h) % L

    def pos(self):
        i = self.pista.indice(self.s)
        return self.pista.punto(self.s) + self.lat * self.pista.derecha[i], self.pista.tangente[i]


class MundoSimulado:
    """Varios coches en el mismo tiempo virtual: los conducidos (CocheSimulado) y los sencillos."""

    def __init__(self, pista, coches, rivales=(), rebufo=0.0):
        self.pista, self.coches, self.rivales, self.rebufo = pista, coches, list(rivales), rebufo
        self.contactos, self._tocando = [], set()
        self.golpes, self._pegados = [], set()

    def _todos(self):
        r = [(p.s, p.lateral, c.vx) for c in self.coches for p in [self.pista.proyectar(c.p, c.i)]]
        return r + [(x.s, x.lat, x.v) for x in self.rivales]

    def ver(self, quien):
        """Función que da los rivales vistos desde ese coche conducido."""
        return lambda: [Rival(k, c.p.copy(), c.vx) for k, c in enumerate(self.coches) if k != quien] + \
            [Rival(k, r.pos()[0], r.v) for k, r in enumerate(self.rivales, len(self.coches))]

    def avanzar(self, dt):
        for _ in range(max(1, round(dt / 0.01))):
            for c in self.coches:
                c.avanzar(0.01)
            todos = self._todos()
            for j, c in enumerate(self.coches if self.rebufo else ()):
                huecos = [(s - todos[j][0]) % self.pista.largo for k, (s, lat, _) in enumerate(todos)
                          if k != j and abs(lat - todos[j][1]) < 1.8]
                c.aire = 1 - self.rebufo * max(0.0, 1 - min(huecos, default=99.0) / 35)
            for k, r in enumerate(self.rivales, len(self.coches)):
                r.avanzar(0.01, [x for j, x in enumerate(todos) if j != k])
            self._contactos(self._todos())
            self._chocar()

    def _chocar(self):
        """Choque muy simple entre los conducidos: se separan y reparten la velocidad con la que se dan.
        `golpes`: (t, a, b, m/s de frente, m/s de lado, metro)."""
        for a in range(len(self.coches)):
            for b in range(a + 1, len(self.coches)):
                x, y = self.coches[a], self.coches[b]
                d = y.p - x.p
                if abs(d[0]) > 5 or abs(d[1]) > 5:
                    continue
                tg = self.pista.tangente[x.i]
                der = np.array([-tg[1], tg[0]])
                ds, dl = float(d @ tg), float(d @ der)
                entra, solapa = 4.5 - abs(ds), 1.95 - abs(dl)
                if entra <= 0 or solapa <= 0:
                    self._pegados.discard((a, b))
                    continue
                gira = [math.atan2(math.sin(c.psi) * tg[0] - math.cos(c.psi) * tg[1],
                                   math.cos(c.psi) * tg[0] + math.sin(c.psi) * tg[1]) for c in (x, y)]
                lado = [c.vx * math.sin(g) + c.vy * math.cos(g) for c, g in zip((x, y), gira)]
                frente, junta = 0.0, 0.0
                if solapa < entra:                       # de lado
                    n = math.copysign(1.0, dl)
                    junta = max(0.0, (lado[0] - lado[1]) * n)
                    for c, u, g in ((x, -1, gira[0]), (y, 1, gira[1])):
                        c.p = c.p + u * n * solapa / 2 * der
                        c.vy += u * n * junta / 2 * math.cos(g)
                else:                                    # por detrás
                    tras, del_ = (x, y) if ds > 0 else (y, x)
                    frente = max(0.0, tras.vx - del_.vx)
                    tras.p, del_.p = tras.p - entra / 2 * tg, del_.p + entra / 2 * tg
                    tras.vx, del_.vx = tras.vx - 0.6 * frente, del_.vx + 0.6 * frente
                if (a, b) not in self._pegados:
                    self.golpes.append((round(x.t, 1), a, b, round(frente, 1), round(junta, 1),
                                        round(float(self.pista.s[x.i]))))
                self._pegados.add((a, b))

    def _contactos(self, t):
        L, ahora = self.pista.largo, set()
        for a in range(len(self.coches)):
            for b in range(a + 1, len(t)):
                ds = (t[b][0] - t[a][0] + L / 2) % L - L / 2
                if abs(ds) < 4.5 and abs(t[b][1] - t[a][1]) < 1.95:
                    ahora.add((a, b))
                    if (a, b) not in self._tocando:
                        self.contactos.append((round(self.coches[0].t, 1), a, b, round(ds, 1),
                                               round(t[b][1] - t[a][1], 1),
                                               round(t[a][2] - t[b][2], 1), round(t[a][0])))
        self._tocando = ahora


class JuegoSimulado:
    """Hace de AC con su app (misma interfaz que canales.Juego): publica todos los coches y obedece las
    órdenes. El coche 0 es el de quien juega. A los demás los lleva una IA mientras nadie los tome."""

    def __init__(self, pista, vreal, coches, ia, puestos, ritmo_persona=0.9, agarre=0.96, semaforo_s=1.0,
                 rebufo=0.0):
        """coches: los de los rivales. ia(k): conductor de la IA; puestos: metro de salida de cada uno."""
        self.persona = RivalSimulado(pista, vreal, puestos[0], ritmo_persona, 0.0, 0.0)
        self.cond, self.pista = [CocheSimulado(pista, c, agarre) for c in coches], pista
        for j, (c, s) in enumerate(zip(self.cond, puestos[1:])):
            c.colocar(s, 2.0 if j % 2 else -2.0)
        self.ia = [ia(k) for k in range(len(coches))]
        self.w = MundoSimulado(pista, self.cond, [self.persona], rebufo)
        self.t, self.n, self.semaforo, self.fin, self.pausa = 0.0, 0, semaforo_s, False, False
        self.ordenes, self.t_orden, self.vueltas, self.modos = {}, -9.0, [0] * len(puestos), []
        self.estado = {"version": VERSION_APP, "online": 0, "fisica": 1, "errores": 0}

    def info(self):
        return self.estado

    def vivo(self):
        return True

    def sec(self):
        return 2 * self.n

    def enviar(self, ordenes, agarre=1.0):
        self.ordenes, self.t_orden = dict(ordenes), self.t

    def soltar(self):
        self.enviar({})

    def coches(self):
        (x, tg), v = self.persona.pos(), self.persona.v
        filas = [[*x, *tg, *(v * tg), 4.3, 2.1, 0, self.vueltas[0], 1, 1, 1, 0, 3, 7000]]
        for k, c in enumerate(self.cond, 1):
            e = c.leer()
            vel = c.vx * e.adelante + c.vy * e.derecha
            filas.append([*e.pos, *e.adelante, *vel, 4.3, 2.1, e.freno, self.vueltas[k], 1, k + 1, e.gas,
                          e.volante, e.marcha, e.rpm])
        return {"sec": self.sec(), "n": len(filas), "empezada": self.t >= self.semaforo, "terminada": self.fin,
                "pausa": self.pausa, "t": self.t, "coches": np.array(filas, float)}

    def avanzar(self, _=None, dt=0.02):
        """Una imagen del juego."""
        self.n += 1
        if self.pausa:
            return
        vivo = self.t - self.t_orden < 0.25
        self.modos.append([(self.ordenes[k].modo if vivo and k in self.ordenes else 0)
                           for k in range(1, len(self.cond) + 1)])
        antes = [self.persona.s, *(float(self.pista.s[c.i]) for c in self.cond)]
        for k, c in enumerate(self.cond, 1):
            o = self.ia[k - 1].decidir(c.leer())
            r = self.ordenes.get(k, Mandos()) if vivo else Mandos()
            if self.t < self.semaforo:
                o = Orden(freno=1.0)
            elif r.modo == 2:
                limite = c.coche.limite_rpm
                o = Orden(r.volante, r.gas, r.freno, {"cambio": (r.sube / limite, 0.89)})
            c.enviar(o)
        if self.t >= self.semaforo:
            self.w.avanzar(dt)
        for k, (a, b) in enumerate(zip(antes, [self.persona.s, *(float(self.pista.s[c.i]) for c in self.cond)])):
            self.vueltas[k] += b < a - 0.5 * self.pista.largo
        self.t += dt
