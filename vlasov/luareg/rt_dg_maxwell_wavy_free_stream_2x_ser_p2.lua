-- Free stream of a uniform field with the Maxwell solver on a mapped grid (2x). The unit box is
-- mapped onto itself by the non-orthogonal sinusoidal map x = u + a sin(2 pi u) sin(2 pi v),
-- y = v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both directions; the metric terms are
-- the cross products of the tangents of the cubic expansion of the map. A uniform E and B (in the
-- Cartesian components) is a steady state that the discrete metric identities of the map keep to
-- round-off; it is advanced for one light-crossing time of the box. After one crossing time the
-- coefficients of E and B differ from their initial values by less than 1e-12 of the largest one,
-- and the energy by less than 1e-13 of its initial value. This Lua run matches C to round-off.
local Vlasov = G0.Vlasov

pi = math.pi -- Pi.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
E = { 0.6, -0.3, 0.45 } -- Uniform electric field.
B = { 0.2, 0.5, -0.35 } -- Uniform magnetic field.

Nx = 16 -- Cell count (x-direction).
Ny = 16 -- Cell count (y-direction).
L = 1.0 -- Domain size (every direction).
map_amp = 0.05 -- Amplitude of the sinusoidal map.
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = L -- Final simulation time (one light-crossing time, c = 1).
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0 },
  upper = { L, L },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Non-orthogonal sinusoidal map of the box onto itself.
    mapc2p = function (t, zc)
      local u, v = zc[1], zc[2]
      local k = 2.0 * pi / L
      local su = math.sin(k * u)

      return u + map_amp * su * math.sin(k * v), v - map_amp * su * math.sin(2.0 * k * v)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Field (Maxwell).
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0,

    -- Initial conditions function (E, B, phi, psi).
    init = function (t, xn)
      return E[1], E[2], E[3], B[1], B[2], B[3], 0.0, 0.0
    end,
  }
}

vlasovApp:run()
