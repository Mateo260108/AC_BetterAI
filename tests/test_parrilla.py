"""Nuestro piloto conduciendo a varios rivales a la vez, con un doble del juego. No necesita AC en marcha."""
import json

import numpy as np
import pytest

from piloto import __main__ as orden
from piloto import canales
from piloto.canales import Juego, Mandos
from piloto.equipo import Equipo
from piloto.parrilla import CONDUCIDO, LIBRE, VIGILADO, Parrilla
from piloto.referencia import PilotoReferencia
from piloto.sesion import Participante, Sesion
from simulacion import JuegoSimulado

Z4 = "bmw_z4_gt3"


@pytest.fixture
def montar(tmp_path, cfg, pista, z4, ref, vreal):
    """Quien juega sale delante y los rivales detrás, en parrilla."""
    def hacer(rivales, s0=4200.0, **kw):
        coches = tuple(Participante(Z4, f"R{k}", 100 - 2 * k, 50) for k in range(rivales + 1))
        equipo = Equipo(Sesion("ks_red_bull_ring", "layout_gp", coches), cfg, entrenos=tmp_path)
        juego = JuegoSimulado(pista, vreal, [z4] * rivales, lambda k: PilotoReferencia(pista, z4, ref),
                              [s0 - 10 * j for j in range(rivales + 1)], **{"ritmo_persona": 1.05, **kw})
        dicho = []
        return juego, Parrilla(equipo, juego, dormir=juego.avanzar, decir=dicho.append), dicho
    return hacer


def test_toma_el_coche_tras_la_salida_y_da_vueltas(montar):
    juego, p, dicho = montar(1)
    p.correr(limite_s=125)
    m = [x[0] for x in juego.modos]
    assert m[10] == VIGILADO                            # la salida la hace la IA, sin agarre extra
    toma = m.index(CONDUCIDO)
    assert 1.5 < toma * 0.02 < 12 and set(m[toma:-2]) == {CONDUCIDO}
    x, = p.resumen()
    assert x["vueltas"] and not x["incidentes"] and x["al_corte_s"] < 3
    assert not juego.ordenes                            # al acabar los devuelve


def test_varios_rivales_a_la_vez_sin_accidentes(montar):
    juego, p, _ = montar(5, ritmo_persona=0.93)
    p.correr(limite_s=80)
    assert all(CONDUCIDO in [x[k] for x in juego.modos] for k in range(5))
    assert not [x for c in p.coches for x in c.incidentes if x[0] != "golpe"]
    assert len({c.piloto.fase for c in p.coches}) == 5   # no planifican todos a la vez


def test_tras_salirse_solo_lo_rescata_la_ia_lo_recupera_y_aprende(montar, tmp_path, pista):
    juego, p, dicho = montar(1)
    hecho = []

    def con_susto(dt):
        if juego.t > 25 and not hecho:
            hecho.append(juego.t)
            c = juego.cond[0]
            c.p = c.p + 12 * pista.derecha[c.i]
        juego.avanzar(dt)
    p.dormir = con_susto
    p.correr(limite_s=60)
    m = [x[0] for x in juego.modos]
    k = round(hecho[0] / 0.02)
    assert VIGILADO in m[k:k + 60] and m[-5] == CONDUCIDO
    assert any("Lo rescata la IA" in x for x in dicho)
    # La próxima vez irá más despacio en esa curva, y solo en esa.
    curva, = p.coches[0].salidas
    antes = p.equipo.modelo(Z4)[3].copy()
    assert p.equipo.aprender([(1, curva)])
    otra = Equipo(p.equipo.sesion, p.equipo.cfg, entrenos=tmp_path).modelo(Z4)[3]
    assert np.flatnonzero(otra != antes).tolist() == [curva] and otra[curva] == 0.99


def test_pausa_y_reinicio_de_la_sesion(montar):
    juego, p, _ = montar(1)
    pasos = []

    def guion(dt):
        pasos.append(1)
        juego.pausa = 700 < len(pasos) < 900
        if len(pasos) == 1200:                          # la sesión vuelve a empezar
            juego.t, juego.semaforo = 0.0, 2.0
            c = juego.cond[0]
            c.t, c.cola = 0.0, c.cola[-1:]
            c.colocar(4190)
        juego.avanzar(dt)
    p.dormir = guion
    p.correr(limite_s=24)
    m = [x[0] for x in juego.modos]
    assert m[990] == CONDUCIDO and VIGILADO in m[1000:1015] and m[-5] == CONDUCIDO


def test_acaba_cuando_cada_rival_cruza_la_meta(montar):
    juego, p, _ = montar(1, s0=3000.0)

    def bandera(dt):
        juego.fin = juego.t > 15
        juego.avanzar(dt)
    p.dormir = bandera
    assert p.correr(limite_s=90) is True
    assert juego.vueltas[1] == 1


def test_si_el_juego_se_cierra_termina(montar):
    juego, p, _ = montar(1)
    p.SIN_JUEGO_S = 0.2
    p.dormir = lambda dt: juego.avanzar(dt) if juego.n < 100 else None
    assert p.correr() is False and not juego.ordenes


def test_un_coche_que_no_se_puede_leer_se_queda_con_la_ia(montar):
    juego, p, dicho = montar(2)
    s = p.equipo.sesion
    p.equipo.sesion = Sesion(s.pista, s.trazado, (*s.coches[:2], Participante("no_existe", "X")))
    p.correr(limite_s=12)
    assert [x.k for x in p.coches] == [1] and any("1 de ellos" in x for x in dicho)
    assert {x[1] for x in juego.modos} == {LIBRE}


def test_canales():
    j = Juego()
    if j.info()["latido"]:
        pytest.skip("el juego está abierto y obedecería estas órdenes")
    j.enviar({1: Mandos(2, -0.25, 1.0, 0.0, 8400, 5100), 23: Mandos(1, freno=0.5)}, 1.0)
    v, n = j.ordenes.leer(), 24
    assert v[0] % 2 == 0 and v[1] == 1.0
    assert (v[2 + 1], v[2 + 23]) == (2, 1)
    campo = {x: v[2 + n * (1 + k):][:n] for k, x in enumerate(("volante", "gas", "freno", "sube", "baja"))}
    assert (campo["volante"][1], campo["gas"][1], campo["freno"][23]) == (-0.25, 1.0, 0.5)
    assert (campo["sube"][1], campo["baja"][1]) == (8400, 5100)
    j.soltar()
    assert not any(j.ordenes.leer()[2:2 + n])
    antes = j.lectura.leer()
    try:
        j.lectura.escribir(2, 2, 1, 0, 0, 9.5, *range(384))
        d = j.coches()
        assert d["n"] == 2 and d["empezada"] and d["coches"].shape == (2, 16)
        assert d["coches"][1][0] == 16 and d["t"] == 9.5
        j.lectura.escribir(3, 2, 1, 0, 0, 9.5, *range(384))
        assert j.coches() is None                       # a medio escribir
    finally:
        j.lectura.escribir(*antes)


def test_orden_rivales_de_principio_a_fin(tmp_path, monkeypatch, capsys, pista, z4, ref, vreal):
    class Doble(JuegoSimulado):
        avisos = 0

        def sec(self):
            self.avanzar()
            self.fin = 14 < self.t < 100
            return super().sec()

        def info(self):                 # primero la app es antigua, luego el circuito no vale, y luego sí
            Doble.avisos += 1
            return dict(super().info(), version=canales.VERSION_APP - (Doble.avisos < 4), fisica=int(Doble.avisos > 10))

        def coches(self):               # tras la bandera, todos cruzan la meta enseguida
            d = super().coches()
            d["coches"][:, 9] += 5 * (self.t > 15)
            return d
    j = Doble(pista, vreal, [z4] * 2, lambda k: PilotoReferencia(pista, z4, ref), [4250, 4240, 4230], 1.05)
    sesion = Sesion("ks_red_bull_ring", "layout_gp", tuple(Participante(Z4, x, 90, 20) for x in "ABC"))
    monkeypatch.setattr(orden, "RAIZ", tmp_path)
    monkeypatch.setattr(orden, "_ultima", lambda: sesion)
    monkeypatch.setattr(canales, "Juego", lambda: j)

    def dormir(s):
        if (tmp_path / "datos").exists():
            raise KeyboardInterrupt
    monkeypatch.setattr(orden.time, "sleep", dormir)
    assert orden.main(["rivales", "--base", "--guardar"]) is None
    dicho = capsys.readouterr().out
    for x in ("es de otra versión", "acaba en (PilotoAC)", "modo base", "rápido y prudente (90/20)",
              "a cargo de nuestro piloto: 2", "Carrera terminada", "vuelven a la IA"):
        assert x in dicho, x
    r = json.loads(next((tmp_path / "datos").glob("*_rivales.json")).read_text(encoding="utf-8"))
    assert [x["nombre"] for x in r] == ["B", "C"]
    assert len(list((tmp_path / "datos").glob("*/rival*.npz"))) == 2
