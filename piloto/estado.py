from dataclasses import dataclass, field

import numpy as np


@dataclass
class Estado:
    """Lo que el piloto sabe de su coche en un instante. Vectores en el plano (x, z) de AC."""

    t: float
    pos: np.ndarray        # centro del coche
    trasero: np.ndarray    # centro del eje trasero
    adelante: np.ndarray   # unitario
    derecha: np.ndarray    # unitario
    v: float               # m/s
    v_lat: float = 0.0     # m/s, positiva a la derecha
    gas: float = 0.0
    freno: float = 0.0
    volante: float = 0.0   # grados
    marcha: int = 0
    rpm: int = 0


@dataclass
class Orden:
    volante: float = 0.0  # [-1, 1] = topes del coche, positivo a la derecha
    gas: float = 0.0      # [0, 1]
    freno: float = 0.0    # [0, 1]
    extra: dict = field(default_factory=dict)
