-- MHD limit of a special relativistic two-fluid Riemann problem with two DG SR Euler fluids and the
-- Maxwell field of the Vlasov app (1x, serendipity p1; c = 1), the counterpart of
-- rt_dg_5m_riem_mhd_limit_1x.c: the relativistic Brio-Wu shock tube, test 1 of D. Balsara (2001),
-- "Total variation diminishing scheme for relativistic magnetohydrodynamics", Astrophys. J. Suppl.
-- 132, 83, with the gas divided between ions and electrons. Ideal gases with gas_gamma = 2 at rest,
-- the total rest-frame mass density 1 (left) and 0.125 (right) in ions and electrons of the same
-- number density (m_i / m_e = 1836.2), the pressure 0.5 (left) and 0.05 (right) of each species, B
-- = (0.5, 1, 0) (left) and (0.5, -1, 0) (right), no electric field, the jump at x = 0.5. q_i / m_i
-- = 1000: the plasma frequency of the left state, omega_p^2 = sum_s q_s^2 n^2 / (epsilon_0 (rho_s +
-- 2 p_s)), is 1.22e3 (skin depth 8.2e-4). As q_i / m_i grows the solution tends to that of SR MHD
-- with the total density and pressure, vlasov/creg/rt_dg_sr_mhd_riem_1x.c (finite volume:
-- moments/creg/rt_sr_mhd_brio_wu.c, the same states on 1024 cells). The fluid-field coupling is the
-- staggered operator split with the implicit fluid-Maxwell source step; the fluids use the HLLC
-- flux with the vertex positivity limiter, and the field the central flux plus a quarter of the
-- upwind penalty of its Riemann solver (upwind_tau = 0.25), with no slope limiter. [0, 1] with 1024
-- cells and copy edges, to t = 0.4, cfl_frac 0.9.
--
-- Figures of merit (1366 steps): L1 differences of the cell averages of the one-fluid state (D,
-- S_x, S_y, tau and B_y; D and tau the sums of the species, S with the momentum E x B and tau with
-- the energy of the field) from those of rt_dg_sr_mhd_riem_1x.c, over the mean magnitudes of the
-- latter: 1.5e-2, 4.6e-2, 1.2e-1, 3.6e-2, 2.3e-2 (from those of moments/creg/rt_sr_mhd_brio_wu.c:
-- 1.5e-2, 4.6e-2, 1.2e-1, 3.6e-2, 2.2e-2). The electron and ion number densities differ by at most
-- 0.55 of the ion density, and by 1.4e-2 on average. This Lua run matches the C twin
-- (vlasov/creg/rt_dg_sr_5m_riem_mhd_limit_1x.c) to round-off.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 2.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 1.0 -- Ion mass.
charge_ion = 1000.0 -- Ion charge.
mass_elc = 1.0 / 1836.2 -- Electron mass.
charge_elc = -charge_ion -- Electron charge.

rhol = 1.0 -- Left total rest-frame mass density.
rhor = 0.125 -- Right total rest-frame mass density.
pl = 0.5 -- Left electron/ion pressure.
pr = 0.05 -- Right electron/ion pressure.

Bx = 0.5 -- Magnetic field (x-direction).
Byl = 1.0 -- Left magnetic field (y-direction).
Byr = -1.0 -- Right magnetic field (y-direction).

-- Derived physical quantities (using normalized code units, c = 1).
rhol_ion = rhol * mass_ion / (mass_ion + mass_elc) -- Left rest-frame ion mass density.
rhor_ion = rhor * mass_ion / (mass_ion + mass_elc) -- Right rest-frame ion mass density.
rhol_elc = rhol * mass_elc / (mass_ion + mass_elc) -- Left rest-frame electron mass density.
rhor_elc = rhor * mass_elc / (mass_ion + mass_elc) -- Right rest-frame electron mass density.

-- Simulation parameters.
Nx = 1024 -- Cell count (configuration space: x-direction).
Lx = 1.0 -- Domain size (configuration space: x-direction).
x0 = 0.5 -- Initial position of the discontinuity.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.4 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electron/ion equations (ideal gas, HLLC fluxes).
elc_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, vdim = 3, rpType = G0.SrEulerRP.HLLC }
ion_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, vdim = 3, rpType = G0.SrEulerRP.HLLC }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Electrons.
  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho, p
      if x < x0 then
        rho, p = rhol_elc, pl -- Left state.
      else
        rho, p = rhor_elc, pr -- Right state.
      end

      -- Electron D, S and tau (at rest).
      return SrEuler.consVars(elc_euler, rho, p / rho, 0.0, 0.0, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Boundary conditions (x-direction).
  },

  -- Ions.
  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = ion_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho, p
      if x < x0 then
        rho, p = rhol_ion, pl -- Left state.
      else
        rho, p = rhor_ion, pr -- Right state.
      end

      -- Ion D, S and tau (at rest).
      return SrEuler.consVars(ion_euler, rho, p / rho, 0.0, 0.0, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Boundary conditions (x-direction).
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    upwindTau = 0.25,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local By = x < x0 and Byl or Byr -- Magnetic field (y-direction).

      return 0.0, 0.0, 0.0, Bx, By, 0.0, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcCopy }, upper = { type = G0.FieldBc.bcCopy } }, -- Boundary conditions (x-direction).
  },
}

-- Run application.
vlasovApp:run()
