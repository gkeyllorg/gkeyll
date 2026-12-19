-- Test the spacetime constructors and the methods of the metric objects, which the Moments and
-- Vlasov apps share: each constructor builds a metric in both apps, each method of a metric
-- equals the function of the same name of the Moments tables (which build the spacetime from its
-- parameters at every call), and the geometry and spacetime inputs of each app take the keys of
-- that app only.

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

-- Spacetimes: the name of the constructor, its table, and the leading arguments the functions of
-- the Moments tables take.
local spacetimes = {
  { name = "Minkowski", inp = { }, args = { } },
  {
    name = "BlackHole",
    inp = { mass = 1.0, spin = 0.7, posX = 0.1, posY = -0.2, posZ = 0.3 },
    args = { 1.0, 0.7, 0.1, -0.2, 0.3 },
  },
  {
    name = "NeutronStar",
    inp = {
      mass = 1.0, spin = 0.3, massQuadrupole = -0.2, spinOctupole = -0.1,
      massHexadecapole = 0.05, posX = 0.1, posY = -0.2, posZ = 0.3,
    },
    args = { 1.0, 0.3, -0.2, -0.1, 0.05, 0.1, -0.2, 0.3 },
  },
  {
    name = "BrillLindquist",
    inp = {
      mass1 = 1.0, mass2 = 0.5, posX1 = -1.0, posY1 = 0.1, posZ1 = 0.0, posX2 = 1.5,
      posY2 = 0.0, posZ2 = -0.1,
    },
    args = { 1.0, 0.5, -1.0, 0.1, 0.0, 1.5, 0.0, -0.1 },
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

local num_compared = 0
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
    local reference = Moments.Spacetime[spacetime.name][method]
    if reference then
      assert(
        same(from_moments, reference(unpack(concat(spacetime.args, args)))),
        spacetime.name .. ":" .. method .. " differs from the function of the Moments table"
      )
      num_compared = num_compared + 1
    end
  end
end
-- The Moments tables hold 15 functions for three of the spacetimes and 9 for the neutron star.
assert(num_compared == 54, "compared " .. num_compared .. " methods with the Moments tables")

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
