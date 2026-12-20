-- Test the spacetime constructors and the methods of the metric objects, which the Moments and
-- Vlasov apps share: each constructor builds a metric in both apps with the same methods, the
-- methods of a metric agree with each other (inverse, determinant, derivatives) and with the
-- closed forms of flat space and of a Kerr-Schild hole without spin, and the geometry and
-- spacetime inputs of each app take the keys of that app only.

local Moments = G0.Moments
local Vlasov = G0.Vlasov

-- Compare two values of the same shape (numbers, booleans or nested tables of them).
local function same(a, b)
  if type(a) ~= "table" then
    return a == b
  end
  for i = 1, #a do
    if not same(a[i], b[i]) then
      return false
    end
  end
  return #a == #b
end

-- Spacetimes: the name of the constructor and its table.
local spacetimes = {
  { name = "Minkowski", inp = { } },
  { name = "BlackHole", inp = { mass = 1.0, spin = 0.7, posX = 0.1, posY = -0.2, posZ = 0.3 } },
  {
    name = "NeutronStar",
    inp = {
      mass = 1.0, spin = 0.3, massQuadrupole = -0.2, spinOctupole = -0.1,
      massHexadecapole = 0.05, posX = 0.1, posY = -0.2, posZ = 0.3,
    },
  },
  {
    name = "BrillLindquist",
    inp = {
      mass1 = 1.0, mass2 = 0.5, posX1 = -1.0, posY1 = 0.1, posZ1 = 0.0, posX2 = 1.5,
      posY2 = 0.0, posZ2 = -0.1,
    },
  },
}

-- Methods at a point, and methods that also take the spacings of the finite differences.
local point_methods = {
  "spatialMetricTensor", "invSpatialMetricTensor", "spatialMetricDeterminant", "lapseFunction",
  "shiftVector", "excisionRegion", "conformalFactor", "bssnConformalFactor",
}
local spacing_methods = {
  "extrinsicCurvatureTensor", "lapseFunctionDer", "shiftVectorDer", "spatialMetricTensorDer",
  "conformalFactorDer", "bssnConformalFactorDer", "bssnConformalFactorDer2",
}

local point = { 0.0, 3.1, -2.3, 1.7 }
local spacing = { 1.0e-3, 2.0e-3, 1.5e-3 }

local function concat(...)
  local out = { }
  for _, list in ipairs({ ... }) do
    for _, value in ipairs(list) do
      out[#out + 1] = value
    end
  end
  return out
end

-- Largest |a - b| over two values of the same shape (numbers or nested tables of them).
local function diff(a, b)
  if type(a) ~= "table" then
    return math.abs(a - b)
  end
  local worst = 0.0
  for i = 1, #a do
    worst = math.max(worst, diff(a[i], b[i]))
  end
  return worst
end

for _, spacetime in ipairs(spacetimes) do
  local moments_metric = Moments.Spacetime[spacetime.name].new(spacetime.inp)
  local vlasov_metric = Vlasov.Spacetime[spacetime.name].new(spacetime.inp)
  for _, method in ipairs(concat(point_methods, spacing_methods)) do
    local has_spacing = false
    for _, name in ipairs(spacing_methods) do
      has_spacing = has_spacing or name == method
    end
    local args = has_spacing and concat(point, spacing) or point
    local from_moments = moments_metric[method](moments_metric, unpack(args))
    local from_vlasov = vlasov_metric[method](vlasov_metric, unpack(args))
    assert(
      same(from_moments, from_vlasov),
      spacetime.name .. ":" .. method .. " differs between the apps"
    )
  end

  -- The inverse and the determinant of the spatial metric.
  local metric = vlasov_metric
  local gam = metric:spatialMetricTensor(unpack(point))
  local gam_inv = metric:invSpatialMetricTensor(unpack(point))
  for i = 1, 3 do
    for j = 1, 3 do
      local prod = 0.0
      for k = 1, 3 do
        prod = prod + gam[i][k] * gam_inv[k][j]
      end
      assert(
        math.abs(prod - (i == j and 1.0 or 0.0)) < 1.0e-12,
        spacetime.name .. ": the inverse of the spatial metric"
      )
    end
  end
  local det = gam[1][1] * (gam[2][2] * gam[3][3] - gam[2][3] * gam[3][2])
    - gam[1][2] * (gam[2][1] * gam[3][3] - gam[2][3] * gam[3][1])
    + gam[1][3] * (gam[2][1] * gam[3][2] - gam[2][2] * gam[3][1])
  assert(
    math.abs(metric:spatialMetricDeterminant(unpack(point)) / det - 1.0) < 1.0e-12,
    spacetime.name .. ": the determinant of the spatial metric"
  )

  -- The derivatives of the lapse, the shift and the spatial metric against central differences
  -- of the methods at a point.
  local step = 1.0e-4
  local ders = {
    { "lapseFunctionDer", "lapseFunction" },
    { "shiftVectorDer", "shiftVector" },
    { "spatialMetricTensorDer", "spatialMetricTensor" },
  }
  for _, pair in ipairs(ders) do
    local der = metric[pair[1]](metric, unpack(concat(point, { step, step, step })))
    for k = 1, 3 do
      local up, lo = { unpack(point) }, { unpack(point) }
      up[k + 1] = up[k + 1] + step
      lo[k + 1] = lo[k + 1] - step
      local f_up = metric[pair[2]](metric, unpack(up))
      local f_lo = metric[pair[2]](metric, unpack(lo))
      local function central(a, b)
        if type(a) ~= "table" then
          return (a - b) / (2.0 * step)
        end
        local out = { }
        for i = 1, #a do
          out[i] = central(a[i], b[i])
        end
        return out
      end
      assert(
        diff(der[k], central(f_up, f_lo)) < 1.0e-6,
        spacetime.name .. ":" .. pair[1] .. " differs from the central difference"
      )
    end
  end
end

-- Flat space.
local flat = Moments.Spacetime.Minkowski.new { }
assert(flat:lapseFunction(unpack(point)) == 1.0, "lapse of flat space")
assert(diff(flat:shiftVector(unpack(point)), { 0.0, 0.0, 0.0 }) == 0.0, "shift of flat space")
assert(
  diff(flat:spatialMetricTensor(unpack(point)), { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }) == 0.0,
  "spatial metric of flat space"
)
assert(not flat:excisionRegion(unpack(point)), "flat space has no excision region")

-- A Kerr-Schild hole of mass M without spin: with H = M / r and l_i = x_i / r, the lapse is
-- 1 / sqrt(1 + 2 H), the shift 2 H l_i / (1 + 2 H) and the spatial metric delta_ij + 2 H l_i l_j;
-- the points inside the horizon r = 2 M are excised.
local schwarzschild = Moments.Spacetime.BlackHole.new { mass = 1.5, spin = 0.0 }
local pos = { point[2], point[3], point[4] }
local rad = math.sqrt(pos[1] ^ 2 + pos[2] ^ 2 + pos[3] ^ 2)
local two_h = 2.0 * 1.5 / rad
local shift = schwarzschild:shiftVector(unpack(point))
local gam = schwarzschild:spatialMetricTensor(unpack(point))
assert(
  math.abs(schwarzschild:lapseFunction(unpack(point)) - 1.0 / math.sqrt(1.0 + two_h)) < 1.0e-14,
  "lapse of the Kerr-Schild hole"
)
for i = 1, 3 do
  assert(
    math.abs(shift[i] - two_h / (1.0 + two_h) * pos[i] / rad) < 1.0e-14,
    "shift of the Kerr-Schild hole"
  )
  for j = 1, 3 do
    local exact = (i == j and 1.0 or 0.0) + two_h * pos[i] * pos[j] / rad ^ 2
    assert(math.abs(gam[i][j] - exact) < 1.0e-14, "spatial metric of the Kerr-Schild hole")
  end
end
assert(schwarzschild:excisionRegion(0.0, 1.0, 1.0, 1.0), "a point inside the horizon")
assert(not schwarzschild:excisionRegion(0.0, 2.0, 2.0, 2.0), "a point outside of the horizon")

-- A derivative has the direction of the derivative as its first index.
local hole = Vlasov.Spacetime.BlackHole.new { mass = 1.0, spin = 0.0 }
local metric_der = hole:spatialMetricTensorDer(0.0, 3.0, 0.0, 0.0, 1.0e-4, 1.0e-4, 1.0e-4)
-- On the x axis of a Kerr-Schild hole without spin, gamma_xx = 1 + 2 M / x.
assert(math.abs(metric_der[1][1][1] + 2.0 / 9.0) < 1.0e-6, "d_x gamma_xx")
assert(math.abs(metric_der[2][1][1]) < 1.0e-6, "d_y gamma_xx")

-- Geometry: the Vlasov app takes a chart, the Moments app the Cartesian one only.
local topology = { { lower = G0.Topology.Physical, upper = G0.Topology.Physical } }
local species = { }
local sphere = { chart = "spherical", topology = topology }
assert(pcall(Vlasov.Geometry.new, sphere), "Vlasov.Geometry did not take a chart")
local ok, err = pcall(Moments.App.new, {
  tEnd = 1.0, nFrame = 1, lower = { 1.0 }, upper = { 2.0 }, cells = { 4 }, cflFrac = 0.9,
  geometry = Moments.Geometry.new(sphere),
})
assert(not ok and string.find(err, "Cartesian", 1, true), "Moments.App took a chart")

-- Spacetime: the Vlasov app takes no excision, the Moments app no frame rotation.
local minkowski = Vlasov.Spacetime.Minkowski.new { }
ok, err = pcall(Moments.App.new, {
  tEnd = 1.0, nFrame = 1, lower = { 1.0 }, upper = { 2.0 }, cells = { 4 }, cflFrac = 0.9,
  geometry = Moments.Geometry.new { topology = topology },
  spacetime = Moments.Spacetime.new { metric = minkowski, frameRotation = 0.1 },
})
assert(not ok and string.find(err, "frame rotation", 1, true), "Moments.App took a frame rotation")
ok, err = pcall(Vlasov.Spacetime.new, { })
assert(not ok and string.find(err, "metric", 1, true), "Spacetime.new took no metric")
assert(pcall(Vlasov.Spacetime.new, { frameRotation = 0.1 }), "a frame rotation needs no metric")
