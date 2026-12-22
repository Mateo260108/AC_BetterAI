"""Nuestro piloto al volante de los rivales de una carrera.

La IA de AC hace la salida; cuando cada coche ya rueda lo toma nuestro piloto. Si uno se sale o se queda
parado se lo devuelve a la IA, que sabe volver a la pista, y lo recupera después.
"""
import time

from .canales import Mandos
from .registro import Registro
from .rivales import estado_de, rival_de
from .supervisor import Supervisor

LIBRE, VIGILADO, CONDUCIDO = 0, 1, 2     # los modos de Mandos
V_TOMA = 20.0            # m/s: por debajo conduce la IA (salida y rescates)
RESCATE_S = 4.0          # mínimo que se deja a la IA tras un accidente
SOLO_M = 12.0            # si se sale sin nadie más cerca que esto, la culpa es suya


class Conducido:
    """Un coche con su piloto."""

    def __init__(self, k, nombre, piloto, reg=None, decir=print):
        self.k, self.nombre, self.piloto, self.reg, self.decir = k, nombre, piloto, reg, decir
        self.pista, self.coche = piloto.pista, piloto.coche
        self.sup = Supervisor(self.pista)
        self.manda, self.t_libre, self.i, self.t = False, -1e9, None, None
        self.tiempos, self.incidentes, self.salidas = [], [], []
        self.puesto, self.al_corte_s = 0, 0.0

    def _ceder(self, t, espera=0.0):
        self.manda, self.t_libre = False, t + espera
        return Mandos(VIGILADO)

    def _puede_tomarlo(self, e, p):
        recto = float(e.adelante @ self.pista.tangente[p.i]) > 0.9 and abs(e.v_lat) < 2.5
        return e.t >= self.t_libre and e.v >= V_TOMA and p.fuera <= 0 and recto

    def tick(self, c, t, empezada):
        """Mandos para este coche en esta imagen. `c`: su fila de Juego.coches()."""
        if self.t is not None and not 0 <= t - self.t < 1.0:       # sesión reiniciada
            self._ceder(t)
            self.i = None
        dt, self.t = 0.0 if self.t is None else t - self.t, t
        self.puesto = int(c[11])
        if c[10] < 0.5:                      # en boxes
            self._ceder(t)
            self.i = None
            return Mandos(LIBRE)
        if not empezada:
            return self._ceder(t)
        e = estado_de(c, t, self.coche.batalla)
        p = self.pista.proyectar(e.pos, self.i)
        self.i = p.i
        if not self.manda:
            if not self._puede_tomarlo(e, p):
                return Mandos(VIGILADO)
            self.piloto.reiniciar()          # sigue con el volante como lo llevaba la IA, sin tirón
            self.piloto.base._volante = min(1.0, max(-1.0, e.volante / self.coche.volante_tope))
            self.sup.empezar(t)
            self.manda = True
        o = self.piloto.decidir(e)
        if self.reg:
            self.reg.anotar(e, o)
        motivo = self.sup.accidente(e, o.extra)
        if motivo:
            self.incidentes.append((motivo, round(p.s)))
            if motivo != "golpe":            # tras un golpe sigue; de lo demás lo saca la IA
                if motivo in ("fuera de pista", "muy lejos de la pista") and self._solo():
                    self.salidas.append(int(self.piloto.base.ref.curva_de[p.i]))
                self.decir(f"{self.nombre}: {motivo} en el metro {p.s:.0f}. Control devuelto a la IA de AC.")
                return self._ceder(t, RESCATE_S)
        tiempo = self.sup.vuelta(e, p.s)
        if tiempo:
            self.tiempos.append(tiempo)
            self.decir(f"{self.nombre}: {tiempo:.2f} s, posición {self.puesto}")
        sube, baja = self.coche.umbrales(e.marcha, e.v, o.gas, *o.extra["cambio"])
        self.al_corte_s += dt * (o.gas > 0.85 and e.rpm > min(sube + 150, self.coche.limite_rpm))
        return Mandos(CONDUCIDO, float(o.volante), float(o.gas), float(o.freno), sube, baja)

    def _solo(self):
        return all(abs(r.ds) > SOLO_M for r in self.piloto.rivales)

    def resumen(self):
        return {"coche": self.k, "nombre": self.nombre, "modelo": self.coche.id, "perfil": str(self.piloto.perfil),
                "puesto": self.puesto, "vueltas": [round(x, 3) for x in self.tiempos],
                "incidentes": self.incidentes, "salidas_solo": self.salidas,
                "perdido_tras_otro_s": {str(k + 1): round(s, 1) for k, s in
                                        sorted(self.piloto.perdido_en.items()) if s >= 0.05},
                "al_corte_s": round(self.al_corte_s, 1), "direccion": round(float(self.piloto.ganancia), 3)}


class Parrilla:
    """Conduce a la vez todos los rivales con cada imagen que publica el juego."""

    MIN_S = 0.015            # con muchas imágenes por segundo no hace falta decidir en todas
    SIN_JUEGO_S = 5.0

    def __init__(self, equipo, juego, datos=None, dormir=time.sleep, decir=print):
        """datos: carpeta donde guardar la telemetría, si se quiere."""
        self.equipo, self.juego, self.datos, self.dormir, self.decir = equipo, juego, datos, dormir, decir
        self.agarre, self.coches, self.vistos = equipo.cfg["rivales"]["agarre"], [], []

    def _formar(self, d):
        nombres = [x.nombre for x in self.equipo.sesion.coches]
        quienes, sin_datos = range(1, min(len(d["coches"]), len(nombres))), {}
        for k in quienes:
            r = rival_de(k, d["coches"][k])
            try:
                q = self.equipo.crear(k, lambda k=k: [x for x in self.vistos if x.id != k], r.largo, r.ancho)
            except ValueError as error:
                sin_datos[str(error)] = sin_datos.get(str(error), 0) + 1
                continue
            # Planificar cuesta: se reparte para que no lo hagan todos en la misma imagen.
            q.cada = max(q.cada, len(quienes))
            q.fase = len(self.coches) % q.cada
            reg = Registro(self.datos / f"rival{k}.npz") if self.datos else None
            self.coches.append(Conducido(k, nombres[k], q, reg, self.decir))
            self.decir(f"  {nombres[k]}: {q.perfil}")
        for error, cuantos in sin_datos.items():
            self.decir(f"{error}. Coches controlados por la IA de AC: {cuantos}.")
        self.decir(f"Rivales controlados: {len(self.coches)}. Ctrl+C para devolverlos a la IA de AC.")

    def _imagen(self, d):
        self.vistos = [rival_de(k, c) for k, c in enumerate(d["coches"]) if c[10] > 0.5]
        return {x.k: x.tick(d["coches"][x.k], d["t"], d["empezada"]) for x in self.coches}

    def correr(self, limite_s=None):
        """Hasta que acabe la carrera (True) o el juego deje de responder (False)."""
        sec, t_ant, ordenes, meta, t0, visto = None, None, {}, None, None, time.monotonic()
        try:
            while time.monotonic() - visto < self.SIN_JUEGO_S:
                d = self.juego.coches() if self.juego.sec() != sec else None
                if d is None or d["n"] < 2:
                    self.dormir(0.001)
                    continue
                sec, visto = d["sec"], time.monotonic()
                if not self.coches:
                    self._formar(d)
                t0 = d["t"] if t0 is None else t0
                if limite_s and d["t"] - t0 > limite_s:
                    return False
                if d["pausa"]:                       # mantiene el control mientras tanto
                    self.juego.enviar(ordenes, self.agarre)
                    self.dormir(0.02)
                    continue
                if t_ant is not None and 0 <= d["t"] - t_ant < self.MIN_S:
                    continue
                t_ant, ordenes = d["t"], self._imagen(d)
                if d["terminada"]:                   # cada uno acaba la vuelta en la que iba
                    meta = meta or {x.k: d["coches"][x.k][9] for x in self.coches}
                    ordenes.update({k: Mandos(LIBRE) for k, v in meta.items() if d["coches"][k][9] > v})
                    if all(ordenes[k].modo == LIBRE for k in meta):
                        return True
                else:
                    meta = None
                self.juego.enviar(ordenes, self.agarre)
            return False
        finally:
            self.juego.soltar()
            for x in self.coches:
                if x.reg:
                    x.reg.guardar()

    def resumen(self):
        return [x.resumen() for x in self.coches]


def contar(filas, decir=print):
    """Resumen legible de una carrera."""
    for x in sorted(filas, key=lambda x: x["puesto"]):
        v, perdido = x["vueltas"], x["perdido_tras_otro_s"]
        decir(f"{x['puesto']:2d}. {x['nombre']}, {x['perfil']}: {len(v)} vueltas"
              + (f", mejor {min(v):.2f} s" if v else "")
              + (f", {len(x['incidentes'])} incidentes" if x["incidentes"] else ""))
        if sum(perdido.values()) >= 1:
            peor = max(perdido, key=perdido.get)
            decir(f"    Tiempo perdido detrás de otros coches: {sum(perdido.values()):.0f} s, sobre todo hacia la curva {peor}.")
        if x["al_corte_s"] > 5:
            decir(f"    Tiempo al límite de revoluciones: {x['al_corte_s']:.0f} s.")
