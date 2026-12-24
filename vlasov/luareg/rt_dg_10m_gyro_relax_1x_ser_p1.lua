-- Gyration and relaxation of the pressure tensor of a uniform DG ten-moment electron fluid at rest
-- in the uniform magnetic field B = B0 z of the Maxwell field of the Vlasov app (1x, periodic). The
-- fluid carries no current, so E stays zero and B constant, and the sources of the implicit source
-- step at the nodes are the whole evolution: the pressure tensor rotates with the gyration of the
-- electrons, and relaxes to isotropy at the rate nu = k0 sqrt(p / rho) with p = tr(p) / 3 (constant
-- in time). With a = (p_xx - p_yy) / 2, the exact solution from p_xy = 0 is
--   a(t) = a0 exp(-nu t) cos(2 Omega t),  p_xy(t) = a0 exp(-nu t) sin(2 Omega t),
-- with Omega = |q| B0 / m (the electrons gyrate counter-clockwise about z), while p_zz - p (and
-- likewise p_xx + p_yy - 2 p) decays as exp(-nu t) and the trace is constant. The source step
-- rotates by the implicit midpoint (Cayley) rule, a phase error of (Omega dt)^2 / 12 per unit
-- phase, and relaxes exactly.
--
-- Figures of merit at t = 4 (2 cells, serendipity p1, 48 steps): the amplitude sqrt(a^2 + p_xy^2)
-- equals a0 exp(-nu t) = 0.18394 to 1.3e-6 and the trace is constant to 2e-14, with p_xz = p_yz =
-- p_zz - p = 0; p_xy = 0.18211 (exact 0.18198) and a = -0.02587 (exact -0.02676), a phase lag of
-- 4.92e-3 of 2 Omega t = 8. At steps of the same size the amplitude is exact to round-off and the
-- lag grows by the Cayley lag of the step, 2 Omega h - 4 atan(Omega h / 2) (4.94e-3 summed over the
-- steps of the run); the changes of the step, at which the time-centred pressure tensor
-- interpolates its rotation over the step, move the amplitude by at most 1.3e-5 and the lag by
-- -1.3e-5 in all.

local Vlasov = G0.Vlasov
local TenMoment = G0.Vlasov.Eq.TenMoment

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.

rho = 1.0 -- Mass density.
pxx = 1.5 -- Pressure tensor (xx-component).
pyy = 0.5 -- Pressure tensor (yy-component).
pzz = 1.0 -- Pressure tensor (zz-component).
B0 = 1.0 -- Magnetic field (z-direction).
k0 = 0.25 -- Closure parameter (relaxation to isotropy at the rate k0 sqrt(p / rho)).

-- Simulation parameters.
Nx = 2 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 4.0 -- Final simulation time.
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
  upper = { Lx },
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
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = TenMoment.new { k0 = k0, rpType = G0.TenMomentRP.Roe },

    init = function (t, xn)
      -- Mass density, momentum density (at rest) and second moment (anisotropic, p_xy = 0).
      return rho, 0.0, 0.0, 0.0, pxx, 0.0, 0.0, pyy, 0.0, pzz
    end,
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, B0, 0.0, 0.0
    end,
  },
}

vlasovApp:run()
