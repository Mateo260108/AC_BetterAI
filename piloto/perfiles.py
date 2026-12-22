"""Cómo conduce cada rival según su fuerza y su agresividad (0-100)."""
import random
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Perfil:
    """Fuerza = ritmo, y lo parejo que es de una curva a otra. Agresividad = cuánto arriesga con otros."""

    fuerza: float = 100.0
    agresividad: float = 50.0
    nombre: str = ""

    def ritmo(self, curvas, c):
        """Parte de la velocidad máxima que usa en cada curva. Cada piloto tiene siempre las mismas curvas
        flojas, y más cuanto más débil: ahí es donde los demás pueden atacarle."""
        azar = random.Random(self.nombre)
        falta = max(0.0, 100.0 - self.fuerza)
        flojea = c["curva_floja"] + c["curva_floja_por_punto"] * falta
        return np.array([1 - c["ritmo_por_punto"] * falta - flojea * azar.random() for _ in range(curvas)])

    @property
    def riesgo(self):
        """De partida, entre lo tranquilo (0) y lo apurado (1) de cada ajuste de [carrera]. Por debajo de
        50 de agresividad es negativo: más prudente que lo tranquilo."""
        x = min(1.0, max(0.0, self.agresividad / 100)) - 0.5
        return (1.2 if x > 0 else 1.0) * x

    @property
    def paciencia(self):
        """Factor sobre el tiempo que aguanta detrás de otro antes de arriesgar más."""
        return 2.0 ** (2 - self.agresividad / 25)

    @property
    def defensa(self):
        """Factor sobre la distancia a la que empieza a defenderse."""
        return min(1.5, self.agresividad / 50)

    def __str__(self):
        f = "muy rápido" if self.fuerza >= 97 else "rápido" if self.fuerza >= 90 else \
            "medio" if self.fuerza >= 80 else "lento"
        a = "prudente" if self.agresividad < 35 else "equilibrado" if self.agresividad <= 65 else "agresivo"
        return f"{f} y {a} ({self.fuerza:.0f}/{self.agresividad:.0f})"
