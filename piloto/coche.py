"""Datos físicos de un coche, leídos de los archivos del juego: agarre, frenos, motor y marchas."""
import configparser
import math
import struct
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

G = 9.81
RHO = 1.2                # densidad del aire
CONDUCTOR_KG = 75.0
V_PRIMERA = 7.0          # m/s: por encima no baja a primera, solo haría patinar las ruedas


def _clave(nombre):
    """Con el nombre de la carpeta se descifra data.acd, como hacen el juego y Content Manager."""
    s, div = [ord(c) for c in nombre.lower()], lambda a, b: int(a / b)
    n, v = len(s), [sum(s), 0, 0, 0x1683, 0x42, 0x65, 0xAB, 0xAB]
    for i in range(0, n - 1, 2):
        v[1] = v[1] * s[i] - s[i + 1]
    for i in range(1, n - 3, 3):
        v[2] = div(v[2] * s[i], s[i + 1] + 0x1B) - 0x1B - s[i - 1]
    v[3] -= sum(s[1:])
    for i in range(1, n - 4, 4):
        v[4] = (s[i] + 0xF) * v[4] * (s[i - 1] + 0xF) + 0x16
    v[5] -= sum(s[0:n - 2:2])
    for x in s[0:n - 2:2]:
        v[6] %= x
    for i in range(n - 1):
        v[7] = div(v[7], s[i]) + s[i + 1]
    return "-".join(str(x % 256) for x in v).encode()


def leer_datos(carpeta):
    """{archivo: texto} de un coche, de su carpeta `data` o de data.acd."""
    if (carpeta / "data").is_dir():
        return {f.name.lower(): f.read_text(encoding="latin1") for f in (carpeta / "data").iterdir() if f.is_file()}
    if not (carpeta / "data.acd").exists():
        raise ValueError(f"No encuentro los datos del coche en {carpeta}")
    b, clave, datos = (carpeta / "data.acd").read_bytes(), _clave(carpeta.name), {}
    o = 8 if struct.unpack_from("<i", b)[0] == -1111 else 0
    while o < len(b):
        n, = struct.unpack_from("<i", b, o)
        nombre = b[o + 4:o + 4 + n].decode("latin1")
        o += 4 + n
        n, = struct.unpack_from("<i", b, o)
        x = np.frombuffer(b, "u1", 4 * n, o + 4)[::4]
        datos[nombre.lower()] = (x - np.resize(np.frombuffer(clave, "u1"), n)).tobytes().decode("latin1")
        o += 4 + 4 * n
    if "car.ini" not in datos or "TOTALMASS" not in datos["car.ini"]:
        raise ValueError(f"Los datos de {carpeta.name} están protegidos y no se pueden leer")
    return datos


class _Datos:
    def __init__(self, carpeta):
        self.d, self.ini = leer_datos(carpeta), {}

    def de(self, archivo, seccion, clave, defecto=0.0):
        """Valor de un .ini; con el tipo de `defecto`."""
        if archivo not in self.ini:
            c = configparser.ConfigParser(strict=False, interpolation=None, allow_no_value=True,
                                          delimiters=("=",), comment_prefixes=(";", "#", "/"),
                                          inline_comment_prefixes=(";", "#", "//"))
            c.read_string("[_]\n" + self.d.get(archivo, ""))
            self.ini[archivo] = c
        x = self.ini[archivo].get(seccion, clave, fallback=None)
        try:
            return defecto if x in (None, "") else type(defecto)(x.strip())
        except ValueError:
            return defecto

    def secciones(self, archivo, prefijo):
        self.de(archivo, "_", "_")
        return [s for s in self.ini[archivo].sections() if s.startswith(prefijo)]

    def tabla(self, nombre):
        """Curva de un .lut: (x, y)."""
        filas = []
        for linea in self.d.get(nombre.lower(), "").splitlines():
            x = linea.split(";")[0].split("|")
            if len(x) == 2:
                try:
                    filas.append((float(x[0]), float(x[1])))
                except ValueError:
                    pass
        return np.array(filas).T if filas else None


@dataclass(frozen=True)
class Coche:
    id: str
    masa: float              # kg, con conductor y algo de combustible
    batalla: float           # m
    peso_delante: float      # parte del peso sobre el eje delantero
    giro_tope: float         # grados que giran las ruedas con el volante en su tope
    volante_tope: float      # grados del volante en su tope
    mu_lat: float
    mu_lon: float
    carga: float             # apoyo aerodinámico, por kg: a·v² (m/s²)
    resistencia: float       # freno aerodinámico, por kg: a·v² (m/s²)
    freno_g: float           # deceleración que darían los frenos a fondo si el agarre bastara
    retiene_g: float         # y la que añade el motor al soltar el gas
    deriva: tuple            # radianes a los que satura cada eje: delante, detrás
    abs: bool
    tc: bool
    motriz: str              # RWD, FWD, AWD
    rpm: tuple               # curva de par
    par: tuple
    rpm_por_ms: tuple        # por marcha, desde la primera
    ralenti: float
    sube_rpm: float          # a las que conviene cambiar
    limite_rpm: float

    def g(self, v):
        """Peso aparente a esa velocidad, en g."""
        return 1 + self.carga * v * v / G

    def lateral(self, v):
        """Aceleración lateral máxima, m/s²."""
        return self.mu_lat * G * self.g(v)

    def en_curva(self, k, uso=1.0):
        """Velocidad con la que una curva de esa curvatura gasta esa parte del agarre."""
        mu = uso * self.mu_lat
        return np.sqrt(mu * G / np.maximum(k - mu * self.carga, 1e-5))       # con mucho apoyo, sin límite

    def frenada(self, v):
        """Deceleración máxima, m/s²."""
        return np.minimum(self.mu_lon * self.g(v), self.freno_g + self.retiene_g) * G + self.resistencia * v * v

    def pedal(self, g, v):
        """Pedal de freno para decelerar `g`; sin ABS nunca tanto que bloquee."""
        x = (g - self.retiene_g - self.resistencia * v * v / G) / self.freno_g
        return min(max(x, 0.0), 1.0 if self.abs else 0.92 * self.mu_lon * self.g(v) / self.freno_g)

    def motor(self, v, marcha=None):
        """Aceleración que da el motor a fondo (m/s²), en esa marcha o en la mejor."""
        mejor = 0.0
        for r in self.rpm_por_ms if marcha is None else (self.rpm_por_ms[marcha - 1],):
            giro = np.maximum(r * v, self.ralenti)
            par = np.where(giro > self.limite_rpm, 0.0, np.interp(giro, self.rpm, self.par))
            mejor = np.maximum(mejor, 0.9 * par * r * 2 * math.pi / 60 / self.masa)
        return mejor

    @property
    def traccion(self):
        """Aceleración que aguantan las ruedas que empujan (m/s²), con lo que se carga atrás al acelerar."""
        peso = {"R": 1.08 - self.peso_delante, "F": self.peso_delante - 0.08}.get(self.motriz[0], 1.0)
        return self.mu_lon * G * peso

    def acelera(self, v):
        """Aceleración a fondo en recta, m/s²."""
        return np.minimum(self.motor(v), self.traccion * self.g(v)) - self.resistencia * v * v - 0.12

    def umbrales(self, marcha, v, gas, sube=None, baja=0.89):
        """Rpm de la marcha actual a las que subir y bajar. Apura al acelerar, y al frenar reduce en cuanto
        el motor lo admite. `sube` y `baja` (rpm tras reducir) son partes del límite del motor."""
        r, g = self.rpm_por_ms, min(marcha, len(self.rpm_por_ms))
        sube = 20000.0 if marcha >= len(r) else self.sube_rpm if sube is None else sube * self.limite_rpm
        if g <= 1 or g == 2 and v > V_PRIMERA:
            return float(sube), 0.0
        tras = baja * self.limite_rpm * (1.0 if gas < 0.05 else 0.87)    # con gas menos, para no ir y volver
        return float(sube), float(tras * r[g - 1] / r[g - 2])

    @property
    def maxima(self):
        v = np.arange(20.0, 130.0)
        return float(v[np.flatnonzero(self.acelera(v) > 0.05)[-1]])


def _agarre(d, eje, fz):
    """Agarre lateral y longitudinal de un eje con esa carga por rueda (N), radio y ángulo límite."""
    i = d.de("tyres.ini", "COMPOUND_DEFAULT", "index", 0)
    s = f"{eje}_{i}" if i else eje
    x = fz / d.de("tyres.ini", s, "fz0", 3000.0)
    return [d.de("tyres.ini", s, f"d{c}_ref", 1.2) * x ** (d.de("tyres.ini", s, f"ls_exp{c}", 0.8) - 1)
            for c in "yx"] + [d.de("tyres.ini", s, "radius", 0.33),
                              math.radians(d.de("tyres.ini", s, "friction_limit_angle", 8.0))]


def _alas(d):
    """Apoyo y resistencia de todas las alas, en N por (m/s)²."""
    total = [0.0, 0.0]
    for s in d.secciones("aero.ini", "WING_"):
        area = d.de("aero.ini", s, "chord", 1.0) * d.de("aero.ini", s, "span", 1.0)
        for k, c in enumerate(("cl", "cd")):
            t = d.tabla(d.de("aero.ini", s, f"lut_aoa_{c}", ""))
            alto = d.tabla(d.de("aero.ini", s, f"lut_gh_{c}", ""))
            if t is not None:
                x = float(np.interp(d.de("aero.ini", s, "angle"), *t)) * d.de("aero.ini", s, f"{c}_gain", 1.0)
                total[k] += 0.5 * RHO * area * x * (float(np.interp(0.07, *alto)) if alto is not None else 1.0)
    return max(0.0, total[0]), max(0.2, total[1])


def _giro_tope(d):
    """Grados que giran las ruedas con el volante en su tope, por la geometría de la dirección.
    En el Z4 GT3 da 17,9 y lo medido en el juego son 17,8."""
    punto = lambda k: np.array([float(x) for x in d.de("suspensions.ini", "FRONT", k, "0,0,0").split(",")[:3]])
    simple = abs(d.de("car.ini", "CONTROLS", "steer_lock", 360.0) / d.de("car.ini", "CONTROLS", "steer_ratio", 15.0))
    alto = "strut_car" if d.de("suspensions.ini", "FRONT", "type", "DWB") == "STRUT" else "wbtyre_top"
    abajo = punto("wbtyre_bottom")
    eje, brazo = punto(alto) - abajo, punto("wbtyre_steer") - abajo
    brazo = float(np.linalg.norm(np.cross(eje, brazo)) / max(1e-6, np.linalg.norm(eje)))
    x = simple * abs(d.de("car.ini", "CONTROLS", "linear_steer_rod_ratio", 0.0)) / max(1e-6, brazo)
    return math.degrees(math.asin(x)) if 0.05 < x < 0.9 else simple


@lru_cache
def cargar_coche(ruta_ac, id):
    d = _Datos(ruta_ac / "content" / "cars" / id)
    masa = d.de("car.ini", "BASIC", "totalmass", 1200.0) + CONDUCTOR_KG
    fz = masa * G / 4
    (yd, xd, _, ad), (yt, xt, radio, at) = (_agarre(d, eje, fz) for eje in ("FRONT", "REAR"))
    delante = d.de("suspensions.ini", "BASIC", "cg_location", 0.5)
    apoyo, freno = _alas(d)
    rpm, par = d.tabla(d.de("engine.ini", "HEADER", "power_curve", "power.lut"))
    soplo = np.zeros(len(rpm))
    for s in d.secciones("engine.ini", "TURBO_"):
        p = d.de("engine.ini", s, "max_boost") * np.minimum(
            1, (np.maximum(rpm, 0) / max(1.0, d.de("engine.ini", s, "reference_rpm", 3000.0)))
            ** d.de("engine.ini", s, "gamma", 1.0))
        soplo += np.minimum(p, d.de("engine.ini", s, "wastegate", 9.0) or 9.0)
    par = np.maximum(0, par) * (1 + soplo)
    limite = d.de("engine.ini", "ENGINE_DATA", "limiter", float(rpm[-1])) or float(rpm[-1])
    n, final = d.de("drivetrain.ini", "GEARS", "count", 5), d.de("drivetrain.ini", "GEARS", "final", 4.0)
    marchas = tuple(d.de("drivetrain.ini", "GEARS", f"gear_{k}", 1.0) * final * 30 / math.pi / (0.98 * radio)
                    for k in range(1, n + 1))
    potencia = np.where(rpm <= limite, par * rpm, 0)
    sube = min(0.975 * limite, max(1.06 * float(rpm[np.argmax(potencia)]), 0.9 * limite))
    marcha = marchas[len(marchas) // 2]                   # la retención, en una marcha media
    retiene = d.de("engine.ini", "COAST_REF", "torque", 60.0) * 0.8 * marcha * math.pi / 30 / masa / G
    return Coche(
        id, masa, d.de("suspensions.ini", "BASIC", "wheelbase", 2.6), delante,
        _giro_tope(d), abs(d.de("car.ini", "CONTROLS", "steer_lock", 360.0)),
        min(yd, yt), min(xd, xt), apoyo / masa, freno / masa,
        2 * d.de("brakes.ini", "DATA", "max_torque", 3000.0) / radio / masa / G, min(0.25, retiene), (ad, at),
        bool(d.de("electronics.ini", "ABS", "present", 0)),
        bool(d.de("electronics.ini", "TRACTION_CONTROL", "present", 0)),
        d.de("drivetrain.ini", "TRACTION", "type", "RWD"), tuple(rpm), tuple(par), marchas,
        d.de("engine.ini", "ENGINE_DATA", "minimum", 1000.0), sube, limite)
