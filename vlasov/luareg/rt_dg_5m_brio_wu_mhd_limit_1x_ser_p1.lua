-- MHD limit of the Brio-Wu shock tube (M. Brio and C. C. Wu (1988), J. Comput. Phys. 75, 400) with
-- the 5-moment equations of ions and electrons and Maxwell's equations, with two DG 5-moment
-- (Euler) fluids and the Maxwell field of the Vlasov app (1x, serendipity p1): the states of
-- moments/creg/rt_mhd_brio_wu.c, gas_gamma = 2, total mass density 1 (left) and 0.125 (right),
-- total pressure 1 and 0.1, B = (0.75, 1, 0) and (0.75, -1, 0), at rest, the jump at x = 0.5, with
-- the mass density and the pressure divided between ions and electrons of the same number density
-- and pressure (m_i / m_e = 1836.2). mu_0 = 1 and epsilon_0 = 1e-4: the speed of light is 100, 80
-- times the Alfven speed of the left state, and q_i / m_i = 1000 puts the ion skin depth of the
-- left state at 1e-3 of the interval [0, 1]. As q_i / m_i grows the solution tends to that of ideal
-- MHD, rt_mhd_brio_wu.c. (The two-fluid shock tube with the ion skin depth as wide as the interval,
-- which resolves the dispersive waves of the two fluids, is vlasov/creg/rt_dg_5m_riem_1x.c.) The
-- fluid-field coupling is the staggered operator split with the implicit fluid-Maxwell source step;
-- the fluids use the HLLC flux with the vertex positivity limiter, and the field the central flux
-- plus a quarter of the upwind penalty of its Riemann solver (upwind_tau = 0.25), with no slope
-- limiter. [0, 1] with 1000 cells and copy edges, to t = 0.1, cfl_frac 0.9.
--
-- Figures of merit (33334 steps): L1 differences of the cell averages from those of
-- moments/creg/rt_mhd_brio_wu.c at 10000 cells (-x 10000) averaged onto these cells, over the L1
-- norms of the latter: total mass density 1.5e-2, total pressure 2.8e-2, B_y 3.0e-2, mass-weighted
-- u_x 1.3e-1 and u_y 1.8e-1. The electron and ion number densities differ by at most 0.072 of the
-- ion density, and by 4.3e-4 on average. The finite-volume counterpart
-- moments/creg/rt_5m_brio_wu_mhd_limit.c (4000 cells) is at 1.6e-2, 3.3e-2, 3.5e-2, 1.6e-1 and
-- 2.2e-1 from the same reference. This Lua run matches the C twin
-- (vlasov/creg/rt_dg_5m_brio_wu_mhd_limit_1x.c) bit for bit.

local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 2.0 -- Adiabatic index.
epsilon0 = 1.0e-4 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 1.0 -- Proton mass.
charge_ion = 1000.0 -- Proton charge.
mass_elc = 1.0 / 1836.2 -- Electron mass.
charge_elc = -charge_ion -- Electron charge.

rhol = 1.0 -- Left total mass density.
rhor = 0.125 -- Right total mass density.
pl = 0.5 -- Left electron/ion pressure.
pr = 0.05 -- Right electron/ion pressure.

Bx = 0.75 -- Total magnetic field (x-direction).
Byl = 1.0 -- Left total magnetic field (y-direction).
Byr = -1.0 -- Right total magnetic field (y-direction).

-- Derived physical quantities (using normalized code units).
rhol_ion = rhol * mass_ion / (mass_ion + mass_elc) -- Left ion mass density.
rhor_ion = rhor * mass_ion / (mass_ion + mass_elc) -- Right ion mass density.
rhol_elc = rhol * mass_elc / (mass_ion + mass_elc) -- Left electron mass density.
rhor_elc = rhor * mass_elc / (mass_ion + mass_elc) -- Right electron mass density.

-- Simulation parameters.
Nx = 1000 -- Cell count (configuration space: x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.1 -- Final simulation time.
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
  lower = { 0.0 },
  upper = { 1.0 },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = Euler.new { gasGamma = gas_gamma },

    init = function (t, xn)
      local x = xn[1]

      local rho, p
      if x < 0.5 then
        rho, p = rhol_elc, pl -- Left state.
      else
        rho, p = rhor_elc, pr -- Right state.
      end

      return rho, 0.0, 0.0, 0.0, p / (gas_gamma - 1.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = Euler.new { gasGamma = gas_gamma },

    init = function (t, xn)
      local x = xn[1]

      local rho, p
      if x < 0.5 then
        rho, p = rhol_ion, pl -- Left state.
      else
        rho, p = rhor_ion, pr -- Right state.
      end

      return rho, 0.0, 0.0, 0.0, p / (gas_gamma - 1.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    upwindTau = 0.25,

    init = function (t, xn)
      local x = xn[1]

      local By = x < 0.5 and Byl or Byr

      return 0.0, 0.0, 0.0, Bx, By, 0.0, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcCopy }, upper = { type = G0.FieldBc.bcCopy } },
  },
}

vlasovApp:run()
