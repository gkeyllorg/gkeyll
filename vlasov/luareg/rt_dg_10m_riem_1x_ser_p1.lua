-- Generalized Brio-Wu Riemann problem with two DG ten-moment fluids and the Maxwell field of the
-- Vlasov app (1x), the counterpart of moments/creg/rt_10m_riem.c. The initial conditions follow
-- entry JE4 of Ammar's Simulation Journal
-- (https://ammar-hakim.org/sj/je/je4/je4-twofluid-shock.html), adapted from Section 7.1 of A.
-- Hakim, J. Loverich and U. Shumlak (2006), "A high resolution wave propagation scheme for ideal
-- Two-Fluid plasma equations", Journal of Computational Physics 219 (1): 418-442: m_i / m_e =
-- 1836.2, c = 1, isotropic pressure tensors, and the ion skin depth equal to the width of [0, 1],
-- the interval of the original problem, with the jump at x = 0.5. The domain extends 5 beyond it
-- on each side (as in rt_dg_5m_riem_1x.c): a light signal from the jump that reaches a copy edge
-- returns to [0, 1] no earlier than t = 10.5, after the end of the run. The fluid-field coupling
-- is the staggered operator split with the implicit fluid-Maxwell source step, followed at the
-- nodes by the rotation of the pressure tensors in the magnetic field and their relaxation to
-- isotropy at the rate k0 sqrt(p / rho) with k0 = 5 (exponential integrating factor).
--
-- The fluids use the Roe flux of the Riemann solver (rp_type) with the vertex positivity limiter,
-- and the field the central flux plus a quarter of the upwind penalty of its Riemann solver
-- (upwind_tau = 0.25), with no slope limiter.
--
-- Figures of merit at t = 10 (2048 cells, serendipity p1, 6209 steps), from the cell averages of
-- the whole domain: the ion density lies between 0.1224 and 1.0205, p_xx of the electrons between
-- 4.76e-6 and 5.55e-5, and B_y between -0.00681 and 0.00300. Against the finite-volume counterpart
-- on the same domain at 32768 cells (converged values 0.1224 and 1.0207, 4.76e-6 and 5.55e-5,
-- -0.00681 and 0.00301), the relative L1 differences on [0, 1] are 5.0e-3 in the ion density,
-- 1.4e-2 in the ion velocity, 3.3e-3 and 7.2e-3 in p_xx of the electrons and the ions, and 4.2e-3
-- in B_y; the finite-volume solver at 2048 cells has 8.0e-3, 2.5e-2, 5.1e-3, 1.2e-2 and 4.4e-3.
-- The Lua input gives the same figures (bitwise).

local Vlasov = G0.Vlasov
local TenMoment = G0.Vlasov.Eq.TenMoment

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 1.0 -- Proton mass.
charge_ion = 1.0 -- Proton charge.
mass_elc = 1.0 / 1836.2 -- Electron mass.
charge_elc = -1.0 -- Electron charge.

rhol_ion = 1.0 -- Left ion mass density.
rhor_ion = 0.125 -- Right ion mass density.
pl = 5.0e-5 -- Left electron/ion pressure.
pr = 5.0e-6 -- Right electron/ion pressure.

Bx = 0.75e-2 -- Total magnetic field (x-direction).
Bzl = 1.0e-2 -- Left total magnetic field (z-direction).
Bzr = -1.0e-2 -- Right total magnetic field (z-direction).

k0 = 5.0 -- Closure parameter (relaxation to isotropy at the rate k0 sqrt(p / rho)).

-- Derived physical quantities (using normalized code units).
rhol_elc = rhol_ion * mass_elc / mass_ion -- Left electron mass density.
rhor_elc = rhor_ion * mass_elc / mass_ion -- Right electron mass density.

-- Simulation parameters.
Nx = 2048 -- Cell count (configuration space: x-direction).
x_ext = 5.0 -- Extent beyond [0, 1] on each side (configuration space: x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 100 -- Number of times to calculate field energy.
integrated_mom_calcs = 100 -- Number of times to calculate integrated moments.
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
  lower = { -x_ext },
  upper = { 1.0 + x_ext },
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
    equation = TenMoment.new { k0 = k0, rpType = G0.TenMomentRP.Roe },

    init = function (t, xn)
      local x = xn[1]

      local rho, p
      if x < 0.5 then
        rho, p = rhol_elc, pl -- Left state.
      else
        rho, p = rhor_elc, pr -- Right state.
      end

      return rho, 0.0, 0.0, 0.0, p, 0.0, 0.0, p, 0.0, p -- Isotropic, at rest.
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = TenMoment.new { k0 = k0, rpType = G0.TenMomentRP.Roe },

    init = function (t, xn)
      local x = xn[1]

      local rho, p
      if x < 0.5 then
        rho, p = rhol_ion, pl -- Left state.
      else
        rho, p = rhor_ion, pr -- Right state.
      end

      return rho, 0.0, 0.0, 0.0, p, 0.0, 0.0, p, 0.0, p -- Isotropic, at rest.
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    upwindTau = 0.25,

    init = function (t, xn)
      local x = xn[1]

      local Bz = x < 0.5 and Bzl or Bzr

      return 0.0, 0.0, 0.0, Bx, 0.0, Bz, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcCopy }, upper = { type = G0.FieldBc.bcCopy } },
  },
}

vlasovApp:run()
