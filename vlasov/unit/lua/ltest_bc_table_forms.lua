-- Forms of the boundary-condition tables, of the geometry and of the spacetime in the Lua wrapper.
-- The field, the fluid species and the kinetic species take the same boundary table,
-- { lower = { type = ... }, upper = { type = ... } }, with a side for each physical edge only
-- (either side may be absent); the array form { lower, upper } is an error. The geometry needs a
-- topology with both edges of every direction it lists, and the spacetime needs a metric. A kinetic
-- species takes no geometry function.

local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

local function new_field(bcx)
  return Vlasov.Field.new {
    epsilon0 = 1.0, mu0 = 1.0,

    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    bcx = bcx
  }
end

local function new_fluid(bcx)
  return Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = 1.4 },

    init = function (t, xn)
      return 1.0, 0.0, 0.0, 0.0, 1.0
    end,

    bcx = bcx
  }
end

local function new_species(bcx)
  return Vlasov.Species.new {
    modelID = G0.Model.Default,
    charge = -1.0, mass = 1.0,

    lower = { -6.0 },
    upper = { 6.0 },
    cells = { 8 },

    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.LTE,

        densityInit = function (t, xn)
          return 1.0
        end,
        temperatureInit = function (t, xn)
          return 1.0
        end,
        driftVelocityInit = function (t, xn)
          return 0.0
        end
      }
    },

    bcx = bcx
  }
end

local field_array = { G0.FieldBc.bcSymWall, G0.FieldBc.bcCopy }
local field_table = {
  lower = { type = G0.FieldBc.bcSymWall },
  upper = { type = G0.FieldBc.bcCopy }
}
local species_array = { G0.SpeciesBc.bcReflect, G0.SpeciesBc.bcCopy }
local species_table = {
  lower = { type = G0.SpeciesBc.bcReflect },
  upper = { type = G0.SpeciesBc.bcCopy }
}

-- Field: the table form, either side optional.
assert(pcall(new_field, field_table), "Field: the table form was rejected")
assert(pcall(new_field, { upper = { type = G0.FieldBc.bcCopy } }), "Field: one side was rejected")
assert(pcall(new_field, nil), "Field: no boundary condition was rejected")
assert(not pcall(new_field, field_array), "Field: the array form was accepted")
assert(not pcall(new_field, { lower = { } }), "Field: a side without a type was accepted")
assert(
  not pcall(new_field, { lower = G0.FieldBc.bcSymWall }), "Field: a side that is not a table was accepted"
)

-- Fluid species: the table form, either side optional.
assert(pcall(new_fluid, species_table), "FluidSpecies: the table form was rejected")
assert(
  pcall(new_fluid, { lower = { type = G0.SpeciesBc.bcReflect } }),
  "FluidSpecies: one side was rejected"
)
assert(pcall(new_fluid, nil), "FluidSpecies: no boundary condition was rejected")
assert(not pcall(new_fluid, species_array), "FluidSpecies: the array form was accepted")
assert(not pcall(new_fluid, { upper = { } }), "FluidSpecies: a side without a type was accepted")

-- Kinetic species: the table form, either side optional.
assert(pcall(new_species, species_table), "Species: the table form was rejected")
assert(
  pcall(new_species, { upper = { type = G0.SpeciesBc.bcCopy } }), "Species: one side was rejected"
)
assert(pcall(new_species, nil), "Species: no boundary condition was rejected")
assert(not pcall(new_species, species_array), "Species: the array form was accepted")

-- The boundary conditions that the topology sets are not inputs.
assert(G0.SpeciesBc.bcWedge == nil and G0.SpeciesBc.bcAxis == nil, "SpeciesBc: wedge or axis exists")
assert(G0.FieldBc.bcWedge == nil and G0.FieldBc.bcThetaPole == nil, "FieldBc: wedge or pole exists")

-- Geometry: the topology is needed, with both edges of every direction it lists.
local physical = { lower = G0.Topology.Physical, upper = G0.Topology.Physical }
local periodic = { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }
local axis = { lower = G0.Topology.Axis, upper = G0.Topology.Physical }
assert(
  pcall(Vlasov.Geometry.new, { topology = { physical, periodic } }), "Geometry: a topology was rejected"
)
assert(
  pcall(Vlasov.Geometry.new, { chart = "cylindrical", topology = { axis } }),
  "Geometry: a chart with an axis edge was rejected"
)
assert(
  pcall(
    Vlasov.Geometry.new,
    { mapc2p = function (t, xc) return xc[1] end, topology = { physical } }
  ),
  "Geometry: a mapping was rejected"
)
assert(not pcall(Vlasov.Geometry.new, { }), "Geometry: no topology was accepted")
assert(not pcall(Vlasov.Geometry.new, { topology = { } }), "Geometry: an empty topology was accepted")
assert(
  not pcall(Vlasov.Geometry.new, { topology = { { lower = G0.Topology.Physical } } }),
  "Geometry: a direction with one edge was accepted"
)
assert(
  not pcall(Vlasov.Geometry.new, { topology = { G0.Topology.Periodic } }),
  "Geometry: a direction that is not a table was accepted"
)
assert(
  not pcall(Vlasov.Geometry.new, { chart = "toroidal", topology = { physical } }),
  "Geometry: an unknown chart was accepted"
)

-- Spacetime: the metric is needed, and it is fixed.
local black_hole = Vlasov.Spacetime.BlackHole.new { mass = 1.0, spin = 0.5 }
assert(pcall(Vlasov.Spacetime.new, { metric = black_hole }), "Spacetime: a black hole was rejected")
assert(
  pcall(Vlasov.Spacetime.new, { metric = Vlasov.Spacetime.Minkowski.new { }, evolve = false }),
  "Spacetime: Minkowski with evolve = false was rejected"
)
assert(not pcall(Vlasov.Spacetime.new, { }), "Spacetime: no metric was accepted")
assert(
  not pcall(Vlasov.Spacetime.new, { metric = black_hole, evolve = true }),
  "Spacetime: evolve = true was accepted"
)

-- The geometry of a kinetic species is that of the app: geometry functions are errors.
local function species_with(key)
  return function ()
    local inp = {
      modelID = G0.Model.CanonicalPB,
      charge = 0.0, mass = 1.0,
      lower = { -6.0 }, upper = { 6.0 }, cells = { 8 },
      numInit = 1,
      projections = { { projectionID = G0.Projection.Func, init = function (t, xn) return 1.0 end } },
    }
    inp[key] = function (t, xn) return 1.0 end
    return Vlasov.Species.new(inp)
  end
end
assert(pcall(species_with("unusedKey")), "Species: a canonical species was rejected")
assert(not pcall(species_with("hamiltonian")), "Species: a Hamiltonian function was accepted")
assert(not pcall(species_with("metric")), "Species: a metric function was accepted")
assert(not pcall(species_with("vierbein")), "Species: a vierbein function was accepted")
assert(Vlasov.Geom == nil, "Geom: the preset geometry object exists")
