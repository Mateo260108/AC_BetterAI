-- Puente con el piloto externo (Python) por memoria compartida: publica todos los coches y deja que
-- conduzca a los rivales. El coche de quien juega (0) no se toca nunca. Solo actúa offline.
local VERSION, MAX_COCHES, CAMPOS = 9, 24, 16

local estado = ac.writeMemoryMappedFile('PilotoAC.Estado8',
  'uint32_t version; uint32_t latido; int32_t online; int32_t fisica; int32_t errores;', true)
-- `sec` es impar mientras se escribe, aquí y en las órdenes.
local coches = ac.writeMemoryMappedFile('PilotoAC.Coches8', [[
  uint32_t sec; int32_t n; int32_t empezada; int32_t terminada; int32_t pausa; float t; float d[384];
]], true)
-- modo: 0 = IA del juego; 1 = IA sin su agarre extra; 2 = conduce el piloto externo.
local ordenes = ac.writeMemoryMappedFile('PilotoAC.Rivales8', [[
  uint32_t sec; float agarre; int32_t modo[24];
  float volante[24]; float gas[24]; float freno[24]; float sube[24]; float baja[24];
]], true)
estado.version, estado.errores = VERSION, 0

local AGARRE_IA = 1.2          -- el que AC regala a sus coches
local NO_FRENES = 20           -- con este agarre imaginario, la IA nunca cree que deba frenar
local ultimaOrden, sinNoticias = ordenes.sec, 1
local mios = {}                -- por coche: modo puesto, mandos y lo que hay que devolver

-- Centro de las cuatro ruedas.
local function centro(c)
  local x, z = 0, 0
  for i = 0, 3 do
    local p = c.wheels[i].position
    x, z = x + p.x / 4, z + p.z / 4
  end
  if math.abs(x - c.position.x) + math.abs(z - c.position.z) > 3 then -- ruedas sin actualizar
    return c.position.x, c.position.z
  end
  return x, z
end

local function publicar(sim)
  coches.sec = bit.bor(coches.sec, 1)
  local n, d = math.min(sim.carsCount, MAX_COCHES), coches.d
  for i = 0, n - 1 do
    local c, k = ac.getCar(i), i * CAMPOS
    if c then
      d[k], d[k + 1] = centro(c)
      d[k + 2], d[k + 3] = c.look.x, c.look.z
      d[k + 4], d[k + 5] = c.velocity.x, c.velocity.z
      d[k + 6], d[k + 7] = c.aabbSize.z, c.aabbSize.x
      d[k + 8], d[k + 9] = c.brake, c.lapCount
      d[k + 10] = (c.isActive and not c.isInPitlane and not c.isInPit) and 1 or 0
      d[k + 11], d[k + 12] = c.racePosition, c.gas
      d[k + 13], d[k + 14], d[k + 15] = c.steer, c.gear, c.rpm
    else
      d[k + 10] = 0
    end
  end
  local yo = ac.getCar(0)
  coches.n, coches.t = n, sim.time / 1000
  coches.pausa = (sim.isPaused or sim.isReplayActive) and 1 or 0     -- en la repetición, los coches no son los de ahora
  coches.empezada = sim.isSessionStarted and 1 or 0
  coches.terminada = (yo and yo.isRaceFinished) and 1 or 0
  coches.sec = (coches.sec + 1) % 4294967296
end

local function umbrales(k, x, sube, baja)
  if x.up and math.abs(x.up - sube) < 1 and math.abs(x.down - baja) < 1 then return end
  x.up, x.down = sube, baja
  physics.setAIShiftingThresholds(k, sube, baja)
end

local function devolver(k, x)
  x.mandos.steer, x.mandos.gas, x.mandos.brake, x.mandos.clutch = math.huge, 0, 0, 1
  x.mandos = nil
  physics.setAIThrottleLimit(k, 1)
  physics.setAITyresHint(k, x.neumaticos)
  physics.setAIAeroHint(k, x.aire)
  physics.setAICaution(k, 1)
  physics.setAIAggression(k, x.agresividad)
  umbrales(k, x, x.sube, x.baja)
  physics.setCarAutoShifter(k, x.automatico)
end

local function tomar(k, x)
  x.mandos = ac.overrideCarControls(k)
  if not x.mandos then return false end
  x.up, x.automatico, x.mandos.requestedGearIndex = nil, ac.getCar(k).autoShift, 0
  physics.setCarAutoShifter(k, false)           -- así solo cambia la IA, a nuestras rpm
  if not x.sube then
    local ini = ac.INIConfig.carData(k, 'ai.ini')
    x.sube, x.baja = ini:get('GEARS', 'UP', 8500), ini:get('GEARS', 'DOWN', 5000)
    x.neumaticos, x.aire = ini:get('TYRES', 'HINT', 1), ini:get('PHYSICS_HINTS', 'AERO_HINT', 1)
    x.agresividad = ac.getCar(k).aiAggression
  end
  -- AC se queda con el mayor de los dos pedales: que la IA no quiera frenar nunca.
  physics.setAITyresHint(k, NO_FRENES)
  physics.setAIAeroHint(k, NO_FRENES)
  physics.setAICaution(k, 0)
  physics.setAIAggression(k, 0.95)
  return true
end

local function conducir(k, x)
  local m = x.mandos
  m.steer = math.max(-1, math.min(1, ordenes.volante[k]))
  m.gas, m.brake, m.clutch = ordenes.gas[k], ordenes.freno[k], 1      -- embrague: 1 = suelto
  -- La IA siempre quiere ir a fondo; con este tope pisa lo mismo que nosotros. No vale 0: AC solo le deja
  -- subir de marcha si es ella quien acelera. Las marchas las cambia ella, a las rpm que se le digan.
  physics.setAIThrottleLimit(k, ordenes.gas[k])
  umbrales(k, x, ordenes.sube[k], ordenes.baja[k])
  physics.setAIStopCounter(k, 0)
  physics.preventAIFromRetiring(k)
end

local function gobernar(sim, dt)
  estado.fisica = physics.allowed() and 1 or 0
  if sim.isOnlineRace or estado.fisica == 0 or ordenes.sec % 2 == 1 then return end
  sinNoticias = ordenes.sec ~= ultimaOrden and 0 or sinNoticias + dt
  ultimaOrden = ordenes.sec
  local yo = ac.getCar(0)
  for k = 1, math.min(sim.carsCount, MAX_COCHES) - 1 do
    local c, modo = ac.getCar(k), sinNoticias < 0.25 and ordenes.modo[k] or 0
    local x = mios[k] or { modo = 0 }
    mios[k] = x
    if c and modo ~= x.modo then
      if x.modo == 2 then devolver(k, x) end
      if modo == 2 and not tomar(k, x) then modo = 1 end
      physics.setExtraAIGrip(k, modo == 0 and AGARRE_IA or ordenes.agarre)
      x.igualado = x.igualado and x.modo ~= 0
      x.modo = modo
    end
    if c and x.modo > 0 and c.lapCount == 0 and not (sim.isSessionStarted and x.igualado) then
      -- Mismo combustible que quien juega: la IA suele salir con mucho más.
      if yo.fuel > 1 and math.abs(c.fuel - yo.fuel) > 0.5 then physics.setCarFuel(k, yo.fuel) end
      x.igualado = true
    end
    if x.modo == 2 then conducir(k, x) end
  end
end

function script.update(dt)
  local sim = ac.getSim()
  estado.latido = (estado.latido + 1) % 4294967296
  estado.online = sim.isOnlineRace and 1 or 0
  publicar(sim)
  local bien, fallo = pcall(gobernar, sim, dt)
  if not bien then
    if estado.errores == 0 then ac.error('PilotoAC: ' .. tostring(fallo)) end
    estado.errores = estado.errores + 1
  end
end

function windowMain()
  local suyos = 0
  for _, x in pairs(mios) do suyos = suyos + (x.modo == 2 and 1 or 0) end
  ui.text('Este circuito deja conducir a los rivales: ' .. (estado.fisica == 1 and 'sí' or 'no'))
  ui.text('Rivales que lleva el piloto: ' .. suyos)
end
