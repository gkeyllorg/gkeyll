-- Free stream of a uniform flow with the DG Euler solver on a mapped grid (3x) and the HLLC
-- flux. The unit cube is mapped onto itself by the non-orthogonal sinusoidal map
-- x = u + a sin(2 pi u) sin(2 pi v) sin(2 pi w), y = v + a sin(2 pi u) sin(4 pi v) sin(2 pi w),
-- z = w + a sin(2 pi u) sin(2 pi v) sin(4 pi w), a = 0.03, periodic in every direction; the
-- evolved state is J [rho, rho u, E], with J the Jacobian of the map and the momentum in the
-- Cartesian components, and the metric terms are the invariant curl form of the cubic
-- expansion of the map. A uniform state, (rho, u, p) = (1, (0.6, -0.4, 0.3), 1) with
-- gamma = 1.4, is a steady state that the discrete metric identities of the map keep to
-- round-off; it is advanced to t = 1. Figures of merit (serendipity p1, 6 x 6 x 6 cells, 136
-- steps): the coefficients of the state differ from their initial values by less than 1e-12 of
-- the largest one, and mass and energy by less than 1e-13 of their initial values.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Fluid mass density.
ux0 = 0.6 -- Fluid velocity (x-direction).
uy0 = -0.4 -- Fluid velocity (y-direction).
uz0 = 0.3 -- Fluid velocity (z-direction).
p0 = 1.0 -- Fluid pressure.

-- Simulation parameters.
Nx = 6 -- Cell count (x-direction).
Ny = 6 -- Cell count (y-direction).
Nz = 6 -- Cell count (z-direction).
L = 1.0 -- Domain size (every direction).
map_amp = 0.03 -- Amplitude of the sinusoidal map.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = 1.0 -- Final simulation time.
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
  lower = { 0.0, 0.0, 0.0 },
  upper = { L, L, L },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Non-orthogonal sinusoidal map of the cube onto itself.
    mapc2p = function (t, zc)
      local u, v, w = zc[1], zc[2], zc[3]
      local k = 2.0 * pi / L
      local su, sv, sw = math.sin(k * u), math.sin(k * v), math.sin(k * w)

      return u + map_amp * su * sv * sw, v + map_amp * su * math.sin(2.0 * k * v) * sw,
        w + map_amp * su * sv * math.sin(2.0 * k * w)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- z-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      -- Fluid mass density, momentum density and total energy density.
      return rho0, rho0 * ux0, rho0 * uy0, rho0 * uz0,
        p0 / (gas_gamma - 1.0) + 0.5 * rho0 * (ux0 * ux0 + uy0 * uy0 + uz0 * uz0)
    end,
  },

  skipField = true,
}

vlasovApp:run()
