"""Pilotar con rivales, en el simulador. No necesita AC en marcha."""
import numpy as np
import pytest

from piloto.config import cargar
from piloto.perfiles import Perfil
from piloto.referencia import PilotoReferencia
from piloto.simulador import CocheSimulado
from piloto.supervisor import Supervisor
from piloto.tactica import PilotoCarrera
from simulacion import REBUFO_AC, MundoSimulado, RivalSimulado

cfg = cargar()
AGARRE = 0.96            # con el que el simulador se comporta como AC


@pytest.fixture(autouse=True)
def _comunes(pista, z4, ref, vreal):
    globals().update(pista=pista, z4=z4, ref=ref, vreal=vreal)


def mundo(s0, rivales, perfil=Perfil()):
    base = PilotoReferencia(pista, z4, ref)
    c = CocheSimulado(pista, z4, AGARRE)
    i = pista.indice(s0)
    c.colocar(s0, base.linea[i], 0.9 * vreal[i])
    w = MundoSimulado(pista, [c], [RivalSimulado(pista, vreal, s0 + d, r, lat) for d, r, lat in rivales])
    return c, w, PilotoCarrera(pista, cfg["carrera"], base, w.ver(0), perfil)


def correr(c, w, q, segundos, cada=lambda e, o: None):
    sup = Supervisor(pista)
    while c.t < segundos:
        e = c.leer()
        o = q.decidir(e)
        c.enviar(o)
        motivo = sup.accidente(e, o.extra)
        assert motivo in (None, "parado"), f"{motivo} en {o.extra['s']:.0f}"
        cada(e, o)
        w.avanzar(0.02)


def test_sin_rivales_conduce_igual():
    c, w, q = mundo(500, [])
    solo = PilotoReferencia(pista, z4, ref)

    def igual(e, o):
        x = solo.decidir(e)
        assert (x.volante, x.gas, x.freno) == (o.volante, o.gas, o.freno)
    correr(c, w, q, 20, igual)


def test_sigue_a_uno_igual_de_rapido_sin_tocarlo():
    c, w, q = mundo(900, [(14, 0.97, 0.0)])
    huecos = []
    correr(c, w, q, 40, lambda e, o: huecos.append(o.extra["riv_ds"]))
    assert not w.contactos
    assert 5 < min(huecos) and max(huecos) < 60        # ni encima ni descolgado


@pytest.mark.parametrize("hueco", [18, 35, 50])
def test_no_cambia_de_linea_por_uno_que_va_lejos(hueco):
    """En AC se lanzaba a 25-50 m: el de delante frena antes y parecía lentísimo."""
    c, w, q = mundo(700, [(hueco, 1.0, 0.0)])

    def igual(e, o):
        if o.extra["riv_ds"] > 12:
            assert o.extra["modo"] in ("seguir", "libre") and not q.ocupado
    correr(c, w, q, 40, igual)


def test_no_se_aparta_por_uno_que_se_asoma_detras():
    """Va en paralelo desde que su morro llega a la trasera, no antes."""
    def modos(detras):
        c, w, q = mundo(600, [])
        r = RivalSimulado(pista, q.vreal, 600 - detras, 0.9, 3.0)
        r.v = c.vx
        w.rivales.append(r)
        m = []
        correr(c, w, q, 0.5, lambda e, o: m.append(o.extra["modo"]))
        return set(m)
    assert modos(9) == {"libre"}
    assert "paralelo" in modos(4)


@pytest.mark.parametrize("s0, ritmo", [(500, 0.8), (500, 0.9), (2700, 0.93)])
def test_apura_el_rebufo_y_sale_en_el_ultimo_momento(s0, ritmo):
    c, w, q = mundo(s0, [(25, ritmo, 0.0)])
    salidas, antes = [], [""]

    def mira(e, o):
        if o.extra["modo"] == "adelantar" and antes[0] in ("seguir", "libre"):
            frenando = q.curva_entra[q.i] != q.curva_sig[q.i] or q.a_frenada[q.i] < 2.2 * e.v
            salidas.append((o.extra["riv_ds"], e.v - o.extra["riv_v"], frenando, q.curva_entra[q.i]))
        antes[0] = o.extra["modo"]
    correr(c, w, q, 60, mira)
    assert salidas
    for ds, cierra, frenando, _ in salidas:
        # A medio coche o lo justo para apartarse a tiempo; apurando la frenada, algo más lejos.
        assert ds - 4.6 < (14 if frenando else max(3.6, 1.5 * cierra + 1.5))
    curvas = [x[3] for x in salidas]
    assert len(curvas) == len(set(curvas)) <= 3        # si falla insiste, una vez por recta
    assert all(abs(x[4]) > 1.7 for x in w.contactos)   # roces de lado, nunca por detrás
    assert q.vistos[1].ds < 0


def nuestros(s0, coches, v=0.88):
    """Varios pilotos nuestros: (metros respecto a s0, ritmo, lateral o None)."""
    cs, bases = [], []
    for ds, f, lat in coches:
        b = PilotoReferencia(pista, z4, ref)
        b.usar(b.params, f)
        c = CocheSimulado(pista, z4, AGARRE)
        i = pista.indice(s0 + ds)
        c.colocar(s0 + ds, b.linea[i] if lat is None else lat, v * vreal[i])
        cs.append(c)
        bases.append(b)
    w = MundoSimulado(pista, cs, rebufo=REBUFO_AC)
    return cs, w, [PilotoCarrera(pista, cfg["carrera"], b, w.ver(k)) for k, b in enumerate(bases)]


def correr_todos(cs, w, q, segundos, cada):
    while cs[0].t < segundos:
        os = [x.decidir(c.leer()) for c, x in zip(cs, q)]
        for c, o in zip(cs, os):
            c.enviar(o)
        assert max(o.extra["fuera"] for o in os) < 1.0, f"fuera en {os[0].extra['s']:.0f}"
        if cada(os):
            return
        w.avanzar(0.02)


def fuertes(w):
    """Golpes que harían trompear a alguien; un roce no cuenta."""
    return [g for g in w.golpes if g[3] > 3 or g[4] > 3]


def test_por_dentro_en_la_frenada_caben_los_dos():
    """Emparejados en la curva 1: el de fuera deja el vértice con tiempo, y ninguno se aparta de más."""
    cs, w, q = nuestros(2700, [(0, 0.94, None), (-14, 1.0, None)])
    paralelo = []

    def mira(os):
        if {x.modo for x in q} == {"paralelo"}:
            paralelo.append(abs(os[0].extra["lateral"] - os[1].extra["lateral"]))
    correr_todos(cs, w, q, 46, mira)
    assert len(paralelo) > 50 and not fuertes(w)
    assert 1.8 < np.median(paralelo) < 3.5             # a menos de coche y medio, sin tocarse casi
    assert q[1].vistos[0].ds < 0                       # y ha pasado


def test_tres_en_paralelo_caben_en_la_curva_2():
    """El de más afuera deja sitio para los dos que tiene dentro."""
    cs, w, q = nuestros(1110, [(0, 1.0, -0.8), (-1, 1.0, 1.8), (-2, 1.0, 4.4)], 0.95)
    apice = pista.s[ref.curvas[1]["apice"]]
    abierto = []

    def mira(os):
        if abs(os[1].extra["s"] - apice) < 3:
            abierto.append([o.extra["lateral"] for o in os])
        return os[1].extra["s"] > 1330
    correr_todos(cs, w, q, 20, mira)
    fuera, medio, dentro = np.median(abierto, axis=0)
    assert fuera < medio - 1.7 and medio < dentro - 1.7
    assert not fuertes(w)


def test_medidor_cuanto_mas_pierde_mas_arriesga():
    c, w, q = mundo(900, [(9, 0.85, 0.0)])
    q._atacar = q._contra = lambda *a: None            # solo mide
    apuros = []
    correr(c, w, q, 14, lambda e, o: apuros.append(q.apuro))
    assert apuros[0] == 0 and apuros[-1] > 0.6
    assert sum(q.perdido_en.values()) == pytest.approx(q.perdido[1], rel=0.05)
    tranquilo, apurado = cfg["carrera"]["morro_m"]
    assert tranquilo < q._riesgo("morro_m") <= apurado
    # Ya sin nadie delante se le va pasando.
    pierde = q.perdido[1]
    w.rivales.clear()
    correr(c, w, q, 24, lambda e, o: None)
    assert q.apuro == 0 and q.perdido[1] < 0.85 * pierde


def test_un_intento_fallido_no_le_quita_la_recta_siguiente():
    c, w, q = mundo(500, [(25, 0.9, 0.0)])
    q.gastado = 0                                      # falló en una curva que ya pasó
    modos = []
    correr(c, w, q, 45, lambda e, o: modos.append(o.extra["modo"]))
    assert "adelantar" in modos and q.vistos[1].ds < 0


def test_aprende_donde_va_lento_el_rival():
    """Lento solo en una curva: en el resto le supone buen ritmo."""
    c, w, q = mundo(900, [(40, 1.0, 0.0)])
    r = w.rivales[0]
    k = ref.curvas[1]
    a, b = pista.s[k["entrada"]], pista.s[k["salida"]] + 20

    def mira(e, o):
        r.ritmo = 0.6 if a < r.s < b else 1.0
    correr(c, w, q, 14, mira)
    v = q.vistos[1]
    curva, recta = (v.ritmo_en(np.array([pista.indice(s)]))[0] for s in ((a + b) / 2, a - 200))
    assert curva < 0.8 and recta > 0.9


def test_contratrazada_entra_abierta_y_sale_por_dentro():
    _, _, q = mundo(500, [])
    for k, c in enumerate(ref.curvas):
        if q.recta_tras[k] < cfg["carrera"]["contra_recta_m"]:
            continue
        linea, _ = q._contratrazada(k)
        d = (linea - q.linea0) * q.interior[k]
        assert d[c["entrada"]] < -0.3 and d[c["apice"]] < -0.2
        assert d[(c["apice"] + int(60 / q.paso)) % pista.n] > 0.1
        assert (linea >= q.minimo - 1e-6).all() and (linea <= q.maximo + 1e-6).all()


def test_si_se_abre_de_lo_planeado_levanta():
    c, w, q = mundo(500, [])
    p, e = pista.proyectar(c.p), c.leer()
    q.ocupado = True
    for giro, lado in ((1.2, -1), (-1.2, 1)):
        q.base.giro = giro                          # a derechas, abrirse es irse a la izquierda
        gas = []
        for metros in (-1.0, 0.3, 0.9, 1.5):
            q.base.linea[p.i] = p.lateral - lado * metros
            o = type("O", (), {"gas": 1.0})()
            q._no_abrirse(e, p, o)
            gas.append(o.gas)
        assert gas[:2] == [1.0, 1.0] and 0 < gas[2] < 1 and gas[3] == 0


def test_no_atropella_si_el_de_delante_se_para():
    c, w, q = mundo(500, [(25, 0.95, 0.0)])

    def para(e, o):
        if e.t > 5:
            w.rivales[0].ritmo = 0.0
    correr(c, w, q, 20, para)
    assert all(abs(x[5]) < 3 for x in w.contactos)     # como mucho, un roce a la misma velocidad


def test_adelanta_a_uno_lento_y_vuelve_a_su_linea():
    c, w, q = mundo(500, [(25, 0.8, 0.0)])
    modos = []
    correr(c, w, q, 25, lambda e, o: modos.append(o.extra["modo"]))
    assert {"adelantar", "paralelo", "libre"} <= set(modos)
    assert q.vistos[1].ds < -10 and not w.contactos
    assert not q.ocupado and q.base.linea is q.linea0


def test_esquiva_un_coche_casi_parado():
    c, w, q = mundo(600, [(180, 0.05, 0.0)])
    correr(c, w, q, 12)
    assert q.vistos[1].ds < 0 and not w.contactos


def test_defiende_solo_de_quien_puede_atacar():
    def modos(ritmo, detras):
        c, w, q = mundo(1700, [])
        r = RivalSimulado(pista, vreal, 1700 - detras, ritmo, margen_s=0.1)
        r.v = c.vx * (1.0 if ritmo > 0.9 else 0.85)
        w.rivales.append(r)
        m = []
        correr(c, w, q, 3, lambda e, o: m.append((o.extra["modo"], o.extra["lateral"])))
        return m
    ataca = modos(1.03, 10)
    assert "defender" in [x for x, _ in ataca]
    assert max(lat for _, lat in ataca) > 2            # la curva 3 es a derechas: tapa la derecha
    assert "defender" not in [x for x, _ in modos(0.8, 13)]
    assert "defender" not in [x for x, _ in modos(1.0, 80)]


def test_la_agresividad_cambia_cuanto_arriesga():
    q = {a: mundo(500, [], Perfil(100, a))[2] for a in (0, 50, 100)}
    tranquilo, apurado = cfg["carrera"]["morro_m"]
    morro = {a: x._riesgo("morro_m") for a, x in q.items()}
    assert morro[0] < morro[50] == tranquilo < morro[100] < apurado
    for x in q.values():
        x.apuro = 1.0                                  # muy apurado, cualquiera acaba arriesgando
        assert x._riesgo("morro_m") == pytest.approx(apurado)

    def espera(a):                                     # segundos detrás de un lento hasta impacientarse
        c, w, x = mundo(900, [(9, 0.85, 0.0)], Perfil(100, a))
        x._atacar = x._contra = lambda *_: None
        t = []
        correr(c, w, x, 14, lambda e, o: t.append(e.t) if x.apuro > 0.3 else None)
        return t[0] if t else 99
    assert espera(100) < espera(50) < espera(0)
