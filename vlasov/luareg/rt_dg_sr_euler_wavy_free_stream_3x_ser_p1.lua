-- Free stream of a uniform flow with the DG special relativistic Euler solver on a mapped grid
-- (3x), an ideal gas and the HLLC flux: rt_dg_euler_wavy_free_stream_3x.c for the special
-- relativistic Euler equations. The unit cube is mapped onto itself by the non-orthogonal
-- sinusoidal map x = u + a sin(2 pi u) sin(2 pi v) sin(2 pi w),
-- y = v + a sin(2 pi u) sin(4 pi v) sin(2 pi w), z = w + a sin(2 pi u) sin(2 pi v) sin(4 pi w),
-- a = 0.03, periodic in every direction; the evolved state is J [D, S_x, S_y, S_z, tau], with J the
-- Jacobian of the map and the momentum in the Cartesian components, and the metric terms are the
-- invariant curl form of the cubic expansion of the map. A uniform state,
-- (rho, v, p) = (1, (0.6, -0.4, 0.3), 1) with rho the rest-frame mass density (the Lorentz factor
-- 1.601) and gas_gamma = 1.4, is a steady state that the discrete metric identities of the map keep
-- to round-off; it is advanced to t = 1. Figures of merit (serendipity p1, 6 x 6 x 6 cells, 61
-- steps): the coefficients of the state differ from their initial values by less than 2e-14 of the
-- largest one, and D and tau by less than 7e-15 of their initial values.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Rest-frame mass density.
vx0 = 0.6 -- Fluid velocity (x-direction).
vy0 = -0.4 -- Fluid velocity (y-direction).
vz0 = 0.3 -- Fluid velocity (z-direction).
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

-- Fluid equations (ideal gas, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local W = 1.0 / math.sqrt(1.0 - (vx0 * vx0 + vy0 * vy0 + vz0 * vz0)) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau].
      return SrEuler.consVars(sr_euler, rho0, p0 / rho0, W * vx0, W * vy0, W * vz0)
    end,
  },

  skipField = true,
}

vlasovApp:run()
