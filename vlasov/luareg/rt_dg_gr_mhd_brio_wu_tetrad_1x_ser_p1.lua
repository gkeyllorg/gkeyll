-- Relativistic Brio-Wu shock tube with the DG GR MHD solver on the Minkowski spacetime (1x,
-- polynomial order 1, characteristic slope limiter and positivity limiter): test 1 of Balsara
-- (2001), an ideal gas of gas_gamma = 2 with B_x = 0.5, rho = 1, p = 1, B_y = 1 (left) and
-- rho = 0.125, p = 0.1, B_y = -1 (right), at rest, discontinuity at x = 0.5, t = 0.4. HLL in the
-- locally flat frame of each face and GLM cleaning with c_h set each step (damping alpha = 0.4).
-- The state is sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi]. GR twin of
-- rt_dg_sr_mhd_brio_wu_1x (HLLD there) and DG twin of moments/creg/rt_gr_mhd_brio_wu_tetrad.c.
-- Variant of rt_dg_gr_mhd_brio_wu_1x with the other Riemann solver.
-- D. Balsara (2001), "Total variation diminishing scheme for relativistic magnetohydrodynamics",
-- Astrophys. J. Suppl. 132, 83.
--
-- Figures of merit (serendipity p1, 512 cells, 670 steps): L1 errors of rho, p, v_x and B^y
-- (rest-frame density and pressure, velocity and field, of the cell averages), over their mean
-- magnitudes, against moments/creg/rt_sr_mhd_brio_wu (HLLD) at 8192 cells, its conserved cell
-- averages averaged to 512 cells: 5.2e-3, 7.2e-3, 1.5e-2, 3.3e-3 (rt_dg_gr_mhd_brio_wu_1x with the
-- Lax flux: the same to two digits). The finite-volume twin on 1024 cells gives 2.9e-2, 3.7e-2,
-- 7.8e-2 and 2.9e-2. B_x stays 0.5 and psi 0 to round-off.

local Vlasov = G0.Vlasov
local GRMHD = G0.Vlasov.Eq.GRMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 2.0 -- Adiabatic index.

rhol = 1.0 -- Left rest-frame mass density.
pl = 1.0 -- Left pressure.
Byl = 1.0 -- Left magnetic field (y-direction).

rhor = 0.125 -- Right rest-frame mass density.
pr = 0.1 -- Right pressure.
Byr = -1.0 -- Right magnetic field (y-direction).

Bx = 0.5 -- Magnetic field (x-direction).
glm_alpha = 0.4 -- Damping of the GLM correction potential.

-- Simulation parameters.
Nx = 512 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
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

-- Fluid equations: GLM with c_h set each step (glmCh = 0).
mhd = GRMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = "hll",
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = glm_alpha,
}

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

  -- Geometry: Minkowski spacetime.
  spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.Minkowski.new { } },

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  mhd = Vlasov.FluidSpecies.new {
    equation = mhd,
    limitFluid = true, -- Characteristic slope limiter.

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho, p, By = rhor, pr, Byr
      if x < x0 then
        rho, p, By = rhol, pl, Byl
      end

      -- sqrt(gamma) [D, S_i, tau, B^i, psi] at rest in the flat metric (sqrt(gamma) = 1), with
      -- psi = 0: tau = rho (h - 1) - p + B^2 / 2.
      local tau = gas_gamma / (gas_gamma - 1.0) * p - p + 0.5 * (Bx * Bx + By * By)
      return rho, 0.0, 0.0, 0.0, tau, Bx, By, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
