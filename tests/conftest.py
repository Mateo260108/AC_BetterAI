from pathlib import Path

import pytest

from piloto.coche import cargar_coche
from piloto.config import cargar
from piloto.pista import Pista
from piloto.referencia import PilotoReferencia, Referencia
from piloto.tactica import perfil_real, tabla

AC = Path(cargar()["juego"]["ruta"])
PISTAS = AC / "content" / "tracks"


def pytest_collection_modifyitems(items):
    if not (AC / "acs.exe").exists():
        for x in items:
            x.add_marker(pytest.mark.skip(reason="Assetto Corsa no está instalado"))


@pytest.fixture(scope="session")
def cfg():
    return cargar()


@pytest.fixture(scope="session")
def pista():
    return Pista.desde_ai(PISTAS / "ks_red_bull_ring" / "layout_gp" / "ai" / "fast_lane.ai")


@pytest.fixture(scope="session")
def z4():
    return cargar_coche(AC, "bmw_z4_gt3")


@pytest.fixture(scope="session")
def ref(pista, z4):
    return Referencia.calculada(pista, z4)


@pytest.fixture(scope="session")
def vreal(pista, z4, ref):
    return perfil_real(pista, PilotoReferencia(pista, z4, ref).perfil, tabla(z4.acelera))
