-- Relativistic Brio-Wu shock tube with the DG SR MHD solver (1x, polynomial order 1, characteristic
-- slope limiter and positivity limiter): test 1 of Balsara (2001), an ideal gas of gas_gamma = 2
-- with B_x = 0.5, rho = 1, p = 1, B_y = 1 (left) and rho = 0.125, p = 0.1, B_y = -1 (right), at
-- rest, discontinuity at x = 0.5, t = 0.4. A fast rarefaction, a slow compound wave, a contact, a
-- slow shock and a fast rarefaction. The HLLD flux (Mignone, Ugliano & Bodo 2009) and the GLM
-- correction with c_h set each step (damping alpha = 0.4). The DG twin of
-- moments/creg/rt_sr_mhd_brio_wu.c and the Lua twin of vlasov/creg/rt_dg_sr_mhd_brio_wu_1x.c.
-- D. Balsara (2001), "Total variation diminishing scheme for relativistic magnetohydrodynamics",
-- Astrophys. J. Suppl. 132, 83.
-- A. Mignone, M. Ugliano & G. Bodo (2009), "A five-wave Harten-Lax-van Leer Riemann solver for
-- relativistic magnetohydrodynamics", Mon. Not. R. Astron. Soc. 393, 1141.
--
-- Figures of merit (serendipity p1, 512 cells, 673 steps): L1 errors of the cell averages of D,
-- S_x, S_y, tau and B_y, over their mean magnitudes, against rt_sr_mhd_brio_wu.c at 8192 cells
-- averaged to 512: 5.7e-3, 1.2e-2, 1.5e-2, 4.7e-3, 3.7e-3 (rt_sr_mhd_brio_wu.c at 512 cells:
-- 6.4e-3, 1.0e-2, 1.9e-2, 5.1e-3, 4.2e-3). The largest D is 1.041 and the smallest S_y -2.644. D
-- and tau change by less than 3e-14 of their initial values, B_x stays 0.5 and psi 0, and S changes
-- by the boundary fluxes, (0.9, -1.0) times t.

local Vlasov = G0.Vlasov
local SrMHD = G0.Vlasov.Eq.SrMHD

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
mhd = SrMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = G0.SrMHDRP.HLLD,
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

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = mhd,
    limitFluid = true, -- Characteristic slope limiter.

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho, p, By = rhor, pr, Byr
      if x < x0 then
        rho, p, By = rhol, pl, Byl
      end

      -- Conserved state [D, S, tau, B, psi] at rest, with psi = 0.
      return SrMHD.consVars(mhd, rho, p / rho, 0.0, 0.0, 0.0, Bx, By, 0.0, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
