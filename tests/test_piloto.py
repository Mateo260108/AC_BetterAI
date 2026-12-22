"""Modo base, entrenamiento, perfiles y preparación. No necesita AC en marcha."""
import shutil

import numpy as np
import pytest

from conftest import AC, PISTAS
from piloto import __main__ as orden
from piloto import equipo as modulo_equipo
from piloto import preparar
from piloto.coche import cargar_coche
from piloto.entrenar import AGARRE_AC, medir
from piloto.perfiles import Perfil
from piloto.pista import Pista
from piloto.referencia import PilotoReferencia, Referencia
from piloto.sesion import Participante, Sesion, leer_sesion
from piloto.simulador import CocheSimulado
from piloto.supervisor import Supervisor

RACE = """[RACE]
TRACK=imola_piloto
CONFIG_TRACK=
MODEL=bmw_z4_gt3
CARS=3
AI_LEVEL=95
[CAR_0]
MODEL=-
DRIVER_NAME=Yo
[CAR_1]
MODEL=lotus_98t
AI_LEVEL=88
AI_AGGRESSION=35
DRIVER_NAME=Ana (88%)
[CAR_2]
MODEL=bmw_z4_gt3
DRIVER_NAME=
"""


@pytest.mark.parametrize("circuito, coche", [
    ("ks_red_bull_ring/layout_gp", "bmw_z4_gt3"), ("imola", "lotus_98t"), ("magione", "abarth500"),
    ("spa", "bmw_z4_gt3"), ("ks_monza66/full", "ks_ford_gt40")])
def test_modo_base_en_cualquier_circuito_y_coche(circuito, coche):
    """Sin entrenar nada: la línea de la IA y la física del coche bastan para dar una vuelta limpia."""
    ruta = PISTAS / circuito / "ai" / "fast_lane.ai"
    if not ruta.exists() or not (AC / "content" / "cars" / coche).exists():
        pytest.skip("no está instalado")
    pista, c = Pista.desde_ai(ruta), cargar_coche(AC, coche)
    ref = Referencia.calculada(pista, c)
    piloto, sim, sup = PilotoReferencia(pista, c, ref), CocheSimulado(pista, c, AGARRE_AC), Supervisor(pista)
    s0 = pista.largo - 300
    sim.colocar(s0, piloto.linea[pista.indice(s0)], 0.8 * piloto.perfil[pista.indice(s0)])
    vuelta = None
    while vuelta is None and sim.t < 400:
        e = sim.leer()
        o = piloto.decidir(e)
        assert not sup.accidente(e, o.extra) and o.extra["fuera"] < 0.5, f"en {o.extra['s']:.0f}"
        vuelta = sup.vuelta(e, o.extra["s"])
        sim.enviar(o)
        sim.avanzar(0.02)
    assert vuelta


def test_entrenar_mejora_guarda_y_conserva_lo_anterior(tmp_path, monkeypatch, capsys, pista, z4, ref):
    monkeypatch.setattr(modulo_equipo.Equipo.__init__, "__defaults__", (False, tmp_path))
    monkeypatch.setattr("piloto.entrenar.PRUEBAS", 12)
    args = ["entrenar", "ks_red_bull_ring/layout_gp", "--coche", "bmw_z4_gt3", "--minutos", "0.3"]
    assert orden.main(args) is None and orden.main(args) is None
    dicho = capsys.readouterr().out
    assert "desde el modo base" in dicho and "Vuelta estimada en AC: de" in dicho and "desde el entrenamiento guardado" in dicho
    carpeta = tmp_path / "ks_red_bull_ring-layout_gp-bmw_z4_gt3"
    nueva, params, datos = Referencia.abrir(pista, carpeta)
    base = medir(pista, z4, ref, ref.parametros(z4), AGARRE_AC)[2]
    vuelta = medir(pista, z4, nueva, params, AGARRE_AC)[2]
    assert vuelta < base - 0.5 and vuelta == pytest.approx(datos["vuelta"], abs=0.02)
    copias = list(carpeta.glob("antes_*"))
    assert len(copias) == ("copia del anterior en" in dicho)
    assert all(Referencia.abrir(pista, x) for x in copias)


def test_lee_la_carrera_de_content_manager(tmp_path):
    (tmp_path / "race.ini").write_text(RACE, encoding="utf-8")
    s = leer_sesion(tmp_path / "race.ini")
    assert s.circuito == ("imola", "") and s.entreno("lotus_98t") == "imola-lotus_98t"
    assert s.coches == (Participante("bmw_z4_gt3", "Yo", 95, 50), Participante("lotus_98t", "Ana", 88, 35),
                        Participante("bmw_z4_gt3", "Rival 2", 95, 50))
    with pytest.raises(ValueError, match="Última carrera"):
        leer_sesion(tmp_path / "nada.ini")


def test_perfiles(cfg):
    f = cfg["fuerza"]
    ritmo = [Perfil(x, 50, "Ana").ritmo(9, f) for x in (70, 85, 100)]
    assert (np.diff(ritmo, axis=0) > 0).all() and ritmo[2].max() <= 1
    assert np.array_equal(ritmo[0], Perfil(70, 50, "Ana").ritmo(9, f))       # la misma persona, los mismos fallos
    assert not np.array_equal(ritmo[0], Perfil(70, 50, "Luis").ritmo(9, f))
    p = [Perfil(100, a) for a in (0, 20, 50, 80, 100)]
    assert [x.riesgo for x in p] == sorted(x.riesgo for x in p) and p[2].riesgo == 0
    assert [x.paciencia for x in p] == sorted((x.paciencia for x in p), reverse=True) and p[2].paciencia == 1


@pytest.fixture
def ac_falso(tmp_path):
    (tmp_path / "acs.exe").touch()
    for nombre, trazado in (("ks_red_bull_ring", "layout_gp"), ("imola", "")):
        o, d = PISTAS / nombre / trazado, tmp_path / "content" / "tracks" / nombre
        if not o.exists():
            pytest.skip(f"no está {nombre}")
        for x in ("ai/fast_lane.ai", "data/surfaces.ini"):
            (d / trazado / x).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(o / x, d / trazado / x)
        ui = d / "ui" / trazado
        ui.mkdir(parents=True)
        shutil.copy(PISTAS / nombre / "ui" / trazado / "ui_track.json", ui)
        if trazado:
            shutil.copy(PISTAS / nombre / f"models_{trazado}.ini", d)
        else:
            (d / f"{nombre}.kn5").write_bytes(b"x" * (preparar.ENLAZA_B + 1))
    return tmp_path


def _estado(carpeta):
    return {f: f.read_bytes() for f in carpeta.rglob("*") if f.is_file()}


@pytest.mark.parametrize("pista, trazado, copia", [("ks_red_bull_ring", "layout_gp", "ks_red_bull_ring/layout_gp_piloto"),
                                                   ("imola", "", "imola_piloto")])
def test_crear_circuito_sin_tocar_el_original(ac_falso, pista, trazado, copia):
    pistas = ac_falso / "content" / "tracks"
    antes = _estado(pistas)
    for _ in range(2):                                  # repetirlo no estropea nada
        destino = preparar.crear_circuito(ac_falso, pista, trazado)
    assert destino == pistas / copia
    ahora = _estado(pistas)
    assert all(ahora[f] == x for f, x in antes.items())
    texto = (destino / "data" / "surfaces.ini").read_text(encoding="utf-8")
    assert texto.count("extended-0") == 1 and texto.count("ALLOW_APPS=1") == 1
    Pista.desde_ai(destino / "ai" / "fast_lane.ai")
    ui = pistas / pista / "ui" / (trazado + "_piloto") if trazado else destino / "ui"
    assert "(PilotoAC)" in (ui / "ui_track.json").read_text(encoding="utf-8")
    if not trazado:
        grande = destino / f"{pista}.kn5"
        assert grande.stat().st_nlink == 2 and f"FILE={pista}.kn5" in (destino / "models.ini").read_text()


def test_crear_circuito_avisa_si_no_puede(ac_falso):
    with pytest.raises(ValueError, match="Circuito no encontrado"):
        preparar.crear_circuito(ac_falso, "no_existe")
    f = ac_falso / "content/tracks/imola/data/surfaces.ini"
    f.write_text("[OTRA]\n")
    with pytest.raises(ValueError, match="circuito no creado"):
        preparar.crear_circuito(ac_falso, "imola")
    assert not (ac_falso / "content/tracks/imola_piloto").exists()


def test_instalar_app(ac_falso, tmp_path):
    preparar.instalar_app(ac_falso)
    assert (ac_falso / "apps/lua/PilotoAC/PilotoAC.lua").exists()
    with pytest.raises(ValueError, match="config.toml"):
        preparar.instalar_app(tmp_path / "otro")


def test_devolver_volante(tmp_path):
    guardados = tmp_path / "controllers" / "savedsetups"
    guardados.mkdir(parents=True)
    mio, activo = guardados / "Mi volante (antes de PilotoAC).ini", tmp_path / "controls.ini"
    mio.write_text("[STEER]\nJOY=1\n")
    mando = "[CONTROLLERS]\nPGUID0=028E045E-0000\n[STEER]\nJOY=0\n[THROTTLE]\nAXLE=3\n"
    activo.write_text(mando.replace("028E045E", "C24F046D"))
    preparar.devolver_volante(tmp_path, tmp_path / "copias")
    assert "C24F046D" in activo.read_text() and not (tmp_path / "copias").exists()     # es otro: no lo toca
    activo.write_text(mando)
    preparar.devolver_volante(tmp_path, tmp_path / "copias")
    assert activo.read_text() == mio.read_text()
    assert next((tmp_path / "copias").glob("*.ini")).read_text() == mando


def test_nombres_de_circuito(monkeypatch):
    monkeypatch.setattr(orden, "_ultima", lambda: Sesion("ks_monza66", "full_piloto", ()))
    assert orden._circuito("imola") == ("imola", "")
    assert orden._circuito("ks_monza66\\full") == orden._circuito(None) == ("ks_monza66", "full")
