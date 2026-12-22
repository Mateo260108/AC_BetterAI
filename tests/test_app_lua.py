"""Ejecuta el script real de la app con un Lua local y un juego de mentira. Sin Lua, se omite."""
import ctypes
import os
import re
import struct
from pathlib import Path

import pytest

from piloto.canales import Juego

APP = Path(__file__).parents[1] / "app_lua" / "PilotoAC" / "PilotoAC.lua"
DLL = next((p for p in (os.environ.get("LUA_DLL", ""),
                        r"C:\Program Files\Blackmagic Design\DaVinci Resolve\lua5.1.dll")
            if p and Path(p).exists()), None)

JUEGO = r"""
if jit then jit.off() end      -- sus abortos internos asustan a Windows en las pruebas
math.huge = 1/0
llamadas, mapas, disenos, fisica = {}, {}, {}, true
local function nota(n) return function(...)
  local t = {...}
  for i, v in ipairs(t) do t[i] = tostring(v) end
  llamadas[#llamadas + 1] = n .. '(' .. table.concat(t, ',') .. ')' end end
local function vector(x, z) return { x = x, y = 0, z = z } end
local function ceros() return setmetatable({}, { __index = function() return 0 end }) end
bit = { bor = function(a, b) return (a % 2 == 1 or b % 2 == 0) and a or a + 1 end,
      }
coches = {}
for i = 0, 3 do
  local r = {}
  for j = 0, 3 do r[j] = { position = vector(i * 10, 0), tyreCoreTemperature = 80 } end
  coches[i] = { wheels = r, position = vector(i * 10, 0), look = vector(1, 0), velocity = vector(50, 0),
    aabbSize = { x = 2, y = 1, z = 4.3 }, brake = 0, lapCount = 0, isActive = true, isInPitlane = false,
    isInPit = false, racePosition = i + 1, gas = 0, steer = 0, gear = 3, rpm = 7000, compoundIndex = 0,
    fuel = i == 0 and 30 or 81, previousLapTimeMs = 0, isRaceFinished = false, aiAggression = 0.5, autoShift = i > 0 }
end
sim = { isInMainMenu = false, isOnlineRace = false, carsCount = 4, isPaused = false, time = 1000,
        roadGrip = 1, isSessionStarted = false, controlsWithShifter = true }
mandos = {}
ac = {
  writeMemoryMappedFile = function(n, d)
    local m = setmetatable({}, { __index = function(t, k)
      if d:find('[%s]' .. k .. '%[') then local c = ceros(); rawset(t, k, c); return c end
      assert(d:find('[%s]' .. k .. ';'), 'campo desconocido: ' .. k)
      return 0 end })
    mapas[n], disenos[n] = m, d
    return m
  end,
  getSim = function() return sim end, getCar = function(i) return coches[i] end,
  error = function(x) ultimoError = x end,
  overrideCarControls = function(k) mandos[k] = mandos[k] or {}; return mandos[k] end,
  INIConfig = { carData = function(k, f) return { get = function(_, s, c, d) return d + 0.5 end } end },
}
physics = setmetatable({ allowed = function() return fisica end,
  setCarFuel = function(k, x) nota('setCarFuel')(k, x); coches[k].fuel = x end },
  { __index = function(_, n) return nota(n) end })
ui = {}
script = {}
function hubo(x) for _, v in ipairs(llamadas) do if v == x then return true end end return false end
function ordena(k, modo, volante, gas, freno, sube, baja)
  local r = mapas['PilotoAC.Rivales8']
  r.sec, r.agarre = r.sec + 2, 1
  r.modo[k], r.volante[k], r.gas[k], r.freno[k] = modo, volante or 0, gas or 0, freno or 0
  r.sube[k], r.baja[k] = sube or 8400, baja or 5100
end
function cuadro(dt) llamadas = {}; script.update(dt or 0.02); assert(not ultimoError, ultimoError) end
"""


class Lua:
    def __init__(self):
        L = self.l = ctypes.CDLL(DLL)
        L.luaL_newstate.restype = ctypes.c_void_p
        L.lua_tolstring.restype = ctypes.c_char_p
        L.luaL_openlibs.argtypes = L.lua_close.argtypes = [ctypes.c_void_p]
        L.luaL_loadstring.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.lua_pcall.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 3
        L.lua_tolstring.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        L.lua_settop.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.s = L.luaL_newstate()
        L.luaL_openlibs(self.s)

    def __call__(self, codigo):
        """Ejecuta y devuelve el resultado como texto; un error de Lua hace fallar la prueba."""
        mal = self.l.luaL_loadstring(self.s, codigo.encode()) or self.l.lua_pcall(self.s, 0, 1, 0)
        r = self.l.lua_tolstring(self.s, -1, None)
        self.l.lua_settop(self.s, 0)
        assert not mal, r.decode()
        return r and r.decode()


@pytest.fixture
def lua():
    if not DLL:
        pytest.skip("no hay ningún Lua en este equipo")
    x = Lua()
    x(JUEGO)
    x(APP.read_text(encoding="utf-8"))
    yield x
    x.l.lua_close(x.s)


def test_la_memoria_compartida_mide_lo_mismo_en_los_dos_lados(lua):
    juego = Juego()
    for nombre, canal in (("Estado8", juego.estado), ("Coches8", juego.lectura), ("Rivales8", juego.ordenes)):
        campos = re.findall(r"(uint32_t|int32_t|float) \w+(?:\[(\d+)\])?;", lua(f"return disenos['PilotoAC.{nombre}']"))
        formato = "<" + "".join((n or "1") + {"uint32_t": "I", "int32_t": "i", "float": "f"}[t] for t, n in campos)

        def llano(f):
            return re.sub(r"(\d+)(\w)", lambda m: m[2] * int(m[1]), f)
        assert llano(formato) == llano(canal.f.format), nombre
        assert struct.calcsize(formato) == canal.f.size


def test_salida_con_agarre_justo_y_mismo_combustible(lua):
    lua("""cuadro(); assert(#llamadas == 0)
    ordena(1, 1); cuadro()
    assert(hubo('setExtraAIGrip(1,1)') and hubo('setCarFuel(1,30)'))
    assert(mandos[1] == nil and coches[2].fuel == 81)
    ordena(1, 1); cuadro(); assert(#llamadas == 0)""")


def test_toma_conduce_y_devuelve(lua):
    lua("""sim.isSessionStarted = true
    ordena(1, 2, -0.25, 0.7, 0.1, 8450, 5300); cuadro()
    local m = mandos[1]
    assert(m.steer == -0.25 and m.gas == 0.7 and m.brake == 0.1 and m.clutch == 1 and mandos[2] == nil)
    for _, x in ipairs{'setAIThrottleLimit(1,0.7)', 'setAICaution(1,0)', 'setAITyresHint(1,20)',
      'setAIAeroHint(1,20)', 'setAIStopCounter(1,0)', 'preventAIFromRetiring(1)', 'setCarAutoShifter(1,false)',
      'setAIShiftingThresholds(1,8450,5300)', 'setExtraAIGrip(1,1)'} do assert(hubo(x), x) end
    ordena(1, 2, 0.1, 0.4, 0, 8450, 5300); cuadro()
    assert(m.steer == 0.1 and hubo('setAIThrottleLimit(1,0.4)'))
    assert(not hubo('setAITyresHint(1,20)') and not hubo('setAIShiftingThresholds(1,8450,5300)'))
    for i = 1, 20 do cuadro(0.02) end                       -- dejan de llegar órdenes
    assert(m.steer == math.huge and m.gas == 0 and m.brake == 0)
    ordena(1, 2, 0, 1); cuadro(); assert(mandos[1].gas == 1)            -- y puede retomarlo
    ordena(1, 0); cuadro()                                  -- al devolverlo, todo como estaba
    for _, x in ipairs{'setAIThrottleLimit(1,1)', 'setAITyresHint(1,1.5)', 'setAIAeroHint(1,1.5)',
      'setAICaution(1,1)', 'setAIAggression(1,0.5)', 'setCarAutoShifter(1,true)',
      'setAIShiftingThresholds(1,8500.5,5000.5)', 'setExtraAIGrip(1,1.2)'} do assert(hubo(x), x) end""")


def test_no_toca_nada_sin_permiso_ni_online_ni_a_quien_juega(lua):
    lua("""fisica = false; ordena(1, 2, 0, 1); cuadro(); assert(#llamadas == 0 and not mandos[1])
    fisica = true; sim.isOnlineRace = true; ordena(1, 2, 0, 1); cuadro()
    assert(#llamadas == 0 and not mandos[1])
    sim.isOnlineRace = false; ordena(0, 2, 0, 1); cuadro(); assert(not mandos[0])
    ordena(3, 2, 0, 1)
    local r = mapas['PilotoAC.Rivales8']; r.sec = r.sec + 1      -- a medio escribir
    cuadro(); assert(not mandos[3]); r.sec = r.sec + 1; cuadro(); assert(mandos[3])""")


def test_la_repeticion_cuenta_como_pausa(lua):
    lua("""local d = mapas['PilotoAC.Coches8']
    cuadro(); assert(d.pausa == 0)
    sim.isReplayActive = true; cuadro(); assert(d.pausa == 1)
    sim.isReplayActive = false; cuadro(); assert(d.pausa == 0)
    sim.isPaused = true; cuadro(); assert(d.pausa == 1)""")


def test_publica_todos_los_coches_y_pinta_la_ventana(lua):
    lua("""ui.text = function(x) texto = (texto or '') .. x end
    ordena(1, 2, 0, 1); cuadro(); windowMain()
    local d = mapas['PilotoAC.Coches8']
    assert(d.n == 4 and d.sec % 2 == 0 and d.t == 1 and d.d[16] == 10 and d.d[16 + 15] == 7000)
    assert(texto:find('conducir a los rivales: sí') and texto:find('piloto: 1'))""")
