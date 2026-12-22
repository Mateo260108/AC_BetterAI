# PilotoAC

Rivales para Assetto Corsa que corren como personas: se pegan al rebufo, eligen el momento de adelantar,
aguantan en paralelo y defienden. Tú corres con tu volante; el piloto lleva a los demás coches desde fuera
del juego. **Solo offline.** Vale para cualquier coche y para cualquier circuito cerrado con línea de IA.

## Requisitos

- **Windows** y **Assetto Corsa** para PC (el original, no Competizione ni EVO).
- **[Content Manager](https://acstuff.club/app/)**, para preparar las carreras y elegir la fuerza y la agresividad.
- **Custom Shaders Patch**, que se instala desde Content Manager. Probado con la versión 0.2.11.
- **[uv](https://docs.astral.sh/uv/)**, que descarga Python 3.11 si no lo tienes. Los comandos están en
  [Instalación y pruebas](#instalación-y-pruebas).
- Si Assetto Corsa no está en la carpeta habitual de Steam, cambia `ruta` en `config.toml`.

## Uso

Desde esta carpeta, en PowerShell:

1. **Una vez por circuito**, con AC cerrado: `.\piloto preparar imola` o `.\piloto preparar ks_monza66/full`
   (sin nombre, el de tu última carrera). Instala la app y crea una copia, «... (PilotoAC)»; el original no se toca.
2. **Para correr**: `.\piloto rivales` (o doble clic en `piloto.bat`) y abre en Content Manager una carrera en
   el circuito «... (PilotoAC)». Sirve para todas las carreras que abras, hasta `Ctrl+C`.
3. **Si quieres que vayan más rápido** en un circuito: `.\piloto entrenar`. No hace falta abrir AC.

## Fuerza y agresividad

Salen de los dos deslizadores de Content Manager. Si pones un rango, Content Manager reparte los valores y ordena
la parrilla según sus opciones («AI arrange order», P/W, «Randomization»); el piloto respeta ese reparto.

| | Qué cambia |
|---|---|
| **Opponents strength** | Ritmo: un 0,3 % de velocidad por punto. Los de menos fuerza, además, flojean más en algunas curvas, siempre las mismas para cada nombre |
| **Opponents aggression** | Cuánto arriesga al adelantar, cuánto tarda en impacientarse detrás de otro y desde cuándo se defiende |

Cada rival se anuncia con su perfil, por ejemplo «rápido y prudente (92/20)».

## Los dos modos

- **Base**: la línea de IA que trae el circuito y la física del coche. No hay que entrenar nada.
  `.\piloto rivales --base` lo fuerza aunque haya algo entrenado.
- **Entrenado**: `.\piloto entrenar` prueba cambios de velocidad, frenada, línea y gas en cada curva y se queda
  con los que ganan tiempo. Se usa solo en las siguientes carreras con ese coche y circuito.

`entrenar` usa los rivales y el circuito de la última carrera; también `.\piloto entrenar imola --coche bmw_z4_gt3
--minutos 5`. `Ctrl+C` para y guarda lo mejor. Repetirlo continúa; `--desde-cero` empieza otra vez. Solo sustituye lo
que hubiera si es más rápido, y guarda lo anterior en `antes_<fecha>/`.

Entrena en un simulador propio, unas 200 veces más rápido que el juego por cada procesador. Está ajustado con
vueltas reales del Z4 GT3 en Red Bull Ring; en otros coches puede equivocarse algo. Por eso, si en una carrera
uno se sale solo en una curva, los de su modelo irán un 1 % más despacio ahí la próxima vez
(`entrenamientos/<circuito>-<coche>/carreras_*.json`; bórralo para olvidarlo).

## Durante la carrera

La IA de AC hace la salida y el piloto toma cada coche a 72 km/h. Si uno se sale, la IA lo devuelve a la pista y
luego lo recupera. Llevan tu mismo agarre y combustible: AC da a sus rivales un 20 % más de agarre
(`[rivales] agarre` en `config.toml`). Al acabar queda un resumen en `datos/*_rivales.json`; con `--guardar`,
también la telemetría de cada coche.

## Piezas

| Archivo | Qué hace |
|---|---|
| `coche.py` | Física de cada coche, leída de sus archivos |
| `pista.py` | Línea de IA, bordes, curvatura y perfil de velocidad |
| `control.py` | Volante, gas y freno para seguir una línea y una velocidad |
| `referencia.py` | La vuelta que sigue: calculada (base) o entrenada, con sus parámetros por curva |
| `tactica.py` | Con rivales: seguir, adelantar, paralelo, contratrazada y defensa |
| `rivales.py`, `supervisor.py` | Dónde están los demás; accidentes y tiempos |
| `sesion.py`, `perfiles.py` | La carrera de Content Manager; qué significan fuerza y agresividad |
| `equipo.py`, `parrilla.py` | Monta el piloto de cada rival; los conduce a todos a la vez |
| `simulador.py`, `entrenar.py` | Coche simulado y mejora de tiempos |
| `canales.py`, `app_lua/` | Conexión con la app que corre dentro del juego |
| `preparar.py`, `registro.py` | Instalación y copia de circuitos; telemetría |

## Instalación y pruebas

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```
