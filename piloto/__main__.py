import argparse
import json
import shutil
import sys
import time

import numpy as np

from .config import RAIZ, cargar, documentos
from .sesion import Participante, Sesion, leer_sesion


def _ultima():
    return leer_sesion(documentos() / "race.ini")


def _circuito(texto):
    """«imola» o «ks_monza66/full»; sin nada, el de la última carrera. Siempre el original."""
    if not texto:
        return _ultima().circuito
    pista, _, trazado = texto.replace("\\", "/").partition("/")
    return pista, trazado


def preparar(args, cfg):
    from .preparar import crear_circuito, devolver_volante, instalar_app
    ac = cfg["juego"]["ruta"]
    instalar_app(ac)
    devolver_volante()
    for x in args.circuitos or [None]:
        crear_circuito(ac, *_circuito(x))
    print("Si Content Manager estaba abierto, reinícialo para que vea el circuito.")


def rivales(args, cfg):
    """Lleva a los rivales carrera tras carrera, hasta Ctrl+C."""
    from .canales import VERSION_APP, Juego
    from .equipo import Equipo
    from .parrilla import Parrilla, contar
    juego, avisado = Juego(), None

    def avisar(x):
        nonlocal avisado
        if x != avisado:
            print(x)
        avisado = x
    try:
        while True:
            time.sleep(0.5)
            d = juego.coches()
            if not juego.vivo():
                avisar("Esperando a que abras una carrera en Content Manager. Ctrl+C para salir.")
            elif juego.info()["version"] != VERSION_APP:
                avisar("La app del juego es de otra versión: cierra AC y ejecuta 'piloto preparar'.")
            elif juego.info()["online"]:
                avisar("Sesión online: el piloto solo funciona offline.")
            elif d is None or d["n"] < 2 or d["terminada"]:
                continue
            elif juego.info()["fisica"] != 1:
                avisar("Este circuito no deja conducir a los rivales. Ejecuta 'piloto preparar' y elige el "
                       "que acaba en (PilotoAC).")
            else:
                avisado = None
                carrera(Equipo(_ultima(), cfg, args.base), juego, args.guardar, Parrilla, contar)
    except KeyboardInterrupt:
        print("Parado: los rivales vuelven a la IA de AC.")


def carrera(equipo, juego, guardar, Parrilla, contar):
    s, fecha = equipo.sesion, time.strftime("%Y%m%d_%H%M%S")
    print("Carrera en", " ".join(s.circuito))
    for id in sorted({x.modelo for x in s.coches[1:]}):
        try:
            print(f"  {id}: {'entrenado' if equipo.modelo(id)[-1] else 'modo base'} en este circuito")
        except ValueError:
            pass             # lo cuenta la parrilla
    p = Parrilla(equipo, juego, RAIZ / "datos" / fecha if guardar else None)
    try:
        print("Carrera terminada." if p.correr() else "El juego ha dejado de responder.")
    finally:
        filas = p.resumen()
        if filas:
            contar(filas)
            ruta = RAIZ / "datos" / f"{fecha}_rivales.json"
            ruta.parent.mkdir(exist_ok=True)
            ruta.write_text(json.dumps(filas, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"Resumen en {ruta}")
            for x in equipo.aprender([(x["coche"], c) for x in filas for c in x["salidas_solo"]]):
                print("Se salieron solos:", x)


def entrenar(args, cfg):
    from .entrenar import AGARRE_AC, entrenar, medir
    from .equipo import Equipo
    pista, trazado = _circuito(args.circuito)
    modelos = args.coche or sorted({x.modelo for x in _ultima().coches[1:]})
    equipo = Equipo(Sesion(pista, trazado, tuple(map(Participante, modelos))), cfg, args.desde_cero)
    for id in modelos:
        coche, ref, params, _, entrenado = equipo.modelo(id)
        carpeta, antes = equipo.carpeta(id), medir(equipo.pista, coche, ref, params, AGARRE_AC)[2]
        mejor, habia, copia = antes, (carpeta / "entreno.json").exists(), carpeta / time.strftime("antes_%Y%m%d_%H%M%S")
        print(f"{id} en {pista} {trazado}: {'sigue desde lo entrenado' if entrenado else 'desde el modo base'}. "
              "Ctrl+C para parar y quedarse lo mejor.")

        def guardar(en):
            nonlocal mejor
            t = medir(equipo.pista, coche, ref, en.mejor_params, AGARRE_AC)[2]
            if t >= mejor:
                return
            mejor = t
            if habia and not copia.exists():         # lo anterior nunca se pierde
                copia.mkdir()
                for x in ("entreno.json", "referencia.npz"):
                    shutil.copy2(carpeta / x, copia / x)
            ref.guardar(carpeta, en.mejor_params, origen="simulador", vuelta=round(t, 2))
        entrenar(equipo.pista, coche, ref, params, args.minutos, guardar)
        if mejor == antes:
            print("No ha encontrado nada mejor: se queda como estaba.")
            continue
        print(f"Vuelta estimada en AC: {f'de {antes:.2f} a ' if np.isfinite(antes) else ''}{mejor:.2f} s. "
              f"Guardado en {carpeta}" + (f"; lo anterior, en {copia.name}" if copia.exists() else ""))


def main(argv=None):
    a = argparse.ArgumentParser(prog="piloto", description="Rivales para Assetto Corsa que corren como personas. Solo offline.")
    sub = a.add_subparsers(dest="orden", required=True)
    q = sub.add_parser("preparar", help="instala la app y crea la copia del circuito que deja conducir a los rivales")
    q.add_argument("circuitos", nargs="*", help="p. ej. imola o ks_monza66/full; si no, el de la última carrera")
    q = sub.add_parser("rivales", help="conduce a los rivales de cada carrera que abras (lo que hace si no se le dice nada)")
    q.add_argument("--base", action="store_true", help="no usa lo entrenado: la línea de la IA y la física del coche")
    q.add_argument("--guardar", action="store_true", help="guarda la telemetría en datos/ para analizarla")
    q = sub.add_parser("entrenar", help="mejora los tiempos en un circuito, en el simulador, sin abrir AC")
    q.add_argument("circuito", nargs="?", help="como en preparar; si no, el de la última carrera")
    q.add_argument("--coche", action="append", help="carpeta del coche; se puede repetir. Si no, los de la última carrera")
    q.add_argument("--minutos", type=float, default=10, help="máximo por coche; antes si deja de mejorar")
    q.add_argument("--desde-cero", action="store_true", help="olvida lo entrenado y parte del modo base")
    args = a.parse_args(argv or ["rivales"])
    try:
        return {"preparar": preparar, "rivales": rivales, "entrenar": entrenar}[args.orden](args, cargar())
    except ValueError as e:
        return str(e)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
