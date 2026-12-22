"""La carrera que ha preparado Content Manager: circuito, coches, y la fuerza y agresividad de cada uno.

Content Manager reparte los dos deslizadores («Opponents strength» y «Opponents aggression») y ordena la
parrilla antes de abrir el juego, y deja escrito el valor final de cada coche en race.ini."""
import configparser
import re
from dataclasses import dataclass
from pathlib import Path

SUFIJO = "_piloto"       # el circuito copiado que deja conducir a los rivales, ver preparar.py


@dataclass(frozen=True)
class Participante:
    modelo: str
    nombre: str = ""
    fuerza: float = 100.0         # de 0 a 100
    agresividad: float = 50.0     # de 0 a 100


@dataclass(frozen=True)
class Sesion:
    pista: str
    trazado: str
    coches: tuple                 # el 0 es el de quien juega

    @property
    def circuito(self):
        """(pista, trazado) originales, sin el sufijo de la copia."""
        return self.pista.removesuffix(SUFIJO), self.trazado.removesuffix(SUFIJO)

    def carpeta(self, ac):
        return Path(ac) / "content" / "tracks" / self.pista / self.trazado

    def entreno(self, modelo):
        """Nombre de la carpeta con lo entrenado para ese coche en este circuito."""
        return "-".join(x for x in (*self.circuito, modelo) if x)


def leer_sesion(ruta):
    c = configparser.ConfigParser(strict=False, interpolation=None, comment_prefixes=(";",))
    if not c.read(ruta, encoding="utf-8-sig") or "RACE" not in c:
        raise ValueError(f"No encuentro la última carrera en {ruta}")
    r = c["RACE"]

    def participante(k):
        s = c[f"CAR_{k}"] if f"CAR_{k}" in c else {}
        modelo = s.get("MODEL", "-")
        nombre = re.sub(r"\s*\([^()]*%[^()]*\)$", "", s.get("DRIVER_NAME") or "")   # «Ana (95%)»
        return Participante(r["MODEL"] if modelo == "-" else modelo, nombre or f"Rival {k}",
                            float(s.get("AI_LEVEL") or r.get("AI_LEVEL") or 100),
                            float(s.get("AI_AGGRESSION") or 50))
    return Sesion(r["TRACK"], r.get("CONFIG_TRACK") or "",
                  tuple(participante(k) for k in range(int(r.get("CARS", 1)))))
