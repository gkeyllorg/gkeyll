-- Relativistic cylindrical blast wave with the DG SR MHD solver (2x, polynomial order 1,
-- characteristic slope limiter and positivity limiter; after Komissarov, MNRAS 303, 343 (1999), and
-- Del Zanna, Bucciantini & Londrillo, A&A 400, 397 (2003)): a hot cylinder expands into a cold,
-- magnetized medium; the field confines the explosion across it. The HLLD flux and the GLM
-- correction, copy boundaries. The DG twin of moments/creg/rt_sr_mhd_cyl_blast.c.
--
-- Figures of merit (serendipity p1, 100 x 100 cells, 220 steps): D lies in [8.5e-5, 1.03e-3], the
-- largest |B| is 0.364 and B_x is at least 0.0100 (it is positive everywhere in the exact
-- solution); the mean |div B| dx/|B|, with central differences of the cell averages, is 6.4e-3 and
-- |psi| stays below 5.1e-3; D and tau change by less than 1e-10 of their initial values. Against
-- the twin at 400 x 400 cells, averaged to this grid, the L1 differences of D, S, tau and B are
-- 0.10, 0.070, 0.063 and 0.059 (the twin at 200 x 200 cells: 0.095, 0.055, 0.047 and 0.050). This
-- Lua run differs from the C twin (vlasov/creg/rt_dg_sr_mhd_cyl_blast_2x.c) by 7.9e-4 of the
-- largest value of the conserved state (6.7e-3 for the primitive variables): the two inputs round
-- the initial condition differently, and the run amplifies the difference.

local Vlasov = G0.Vlasov
local SrMHD = G0.Vlasov.Eq.SrMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
rho_in = 1.0e-2 -- Fluid mass density (inside, rest frame).
p_in = 1.0 -- Fluid pressure (inside).
rho_out = 1.0e-4 -- Fluid mass density (outside, rest frame).
p_out = 5.0e-4 -- Fluid pressure (outside).
r0 = 0.8 -- Radius of the hot cylinder.
r1 = 1.0 -- Outer radius of the taper.
B0 = 0.1 -- Magnetic field strength (x-direction).

-- Simulation parameters.
Nx = 100 -- Cell count (x-direction).
Ny = 100 -- Cell count (y-direction).
Lx = 12.0 -- Domain size (x-direction).
Ly = 12.0 -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
-- Damping of the GLM correction potential: none (glmAlpha = 0.0). In SR MHD the cleaning moves the
-- energy of the gas, and with damping (any alpha > 0) the evacuated, magnetically dominated cavity
-- reaches inadmissible states after t ~ 1.5 (see gkyl_wv_sr_mhd.h).
glm_alpha = 0.0

t_end = 4.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: HLLD fluxes with GLM divergence cleaning (the defaults).
sr_mhd = SrMHD.new {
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
  lower = { -0.5 * Lx, -0.5 * Ly },
  upper = { 0.5 * Lx, 0.5 * Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  sr_mhd = Vlasov.FluidSpecies.new {
    equation = sr_mhd,
    limitFluid = true, -- Characteristic slope limiter.

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local r = math.sqrt(x * x + y * y)
      -- Linear taper of density and pressure between the hot cylinder and the ambient medium.
      local f = 0.0
      if r < r0 then
        f = 1.0
      elseif r < r1 then
        f = (r1 - r) / (r1 - r0)
      end
      local rho = rho_out + (rho_in - rho_out) * f -- Fluid mass density (rest frame).
      local p = p_out + (p_in - p_out) * f -- Fluid pressure.

      -- D, S, tau, B and the correction potential: at rest, the field along x.
      return SrMHD.consVars(sr_mhd, rho, p / rho, 0.0, 0.0, 0.0, B0, 0.0, 0.0, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (y-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
