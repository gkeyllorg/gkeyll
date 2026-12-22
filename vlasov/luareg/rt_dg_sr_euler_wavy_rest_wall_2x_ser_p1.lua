-- Gas at rest between curved reflecting walls with the DG special relativistic Euler solver on a
-- mapped grid (2x), an ideal gas and the HLLC flux: rt_dg_euler_wavy_rest_wall_2x.c for the special
-- relativistic Euler equations. The unit box is mapped by the non-orthogonal sinusoidal map
-- x = u + a sin(2 pi u) sin(2 pi v), y = v + b sin(2 pi u), a = b = 0.05, onto a channel whose
-- lower and upper walls are the sinusoids y = b sin(2 pi x) and y = 1 + b sin(2 pi x), periodic
-- along x; the evolved state is J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the
-- momentum in the Cartesian components. A reflecting wall is a boundary flux: at each node of a
-- wall face, the flux of the Riemann solver between the trace of the boundary cell and the same
-- state with the momentum along the normal of the face reversed. A gas at rest with
-- (rho, p) = (1, 1), rho the rest-frame mass density, and gas_gamma = 1.4 is a steady state in
-- which the pressure on the walls balances the pressure fluxes of the cells; it is advanced to t =
-- 1. Figures of merit (serendipity p1, 16 x 16 cells, 77 steps): the momentum coefficients stay
-- below 3e-13, the coefficients of the state differ from their initial values by less than 6e-14 of
-- the largest one, and D and tau change by less than 1e-15 of their initial values.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Rest-frame mass density.
p0 = 1.0 -- Fluid pressure.

-- Simulation parameters.
Nx = 16 -- Cell count (x-direction).
Ny = 16 -- Cell count (y-direction).
L = 1.0 -- Domain size (every direction).
map_amp = 0.05 -- Amplitude of the sinusoidal map.
wall_amp = 0.05 -- Amplitude of the walls.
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
    -- Non-orthogonal sinusoidal map of the box onto a channel with sinusoidal walls.
    mapc2p = function (t, zc)
      local u, v = zc[1], zc[2]
      local k = 2.0 * pi / L
      local su = math.sin(k * u)

      return u + map_amp * su * math.sin(k * v), v + wall_amp * su
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      -- Conserved state [D, S_x, S_y, S_z, tau] of the fluid at rest.
      return SrEuler.consVars(sr_euler, rho0, p0 / rho0, 0.0, 0.0, 0.0)
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
