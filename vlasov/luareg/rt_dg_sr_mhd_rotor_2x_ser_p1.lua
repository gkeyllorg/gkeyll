-- Relativistic rotor with the DG SR MHD solver (2x, polynomial order 1, characteristic slope
-- limiter and positivity limiter; after Del Zanna, Bucciantini & Londrillo, A&A 400, 397 (2003)): a
-- dense disk spins at a rim speed of 0.995 (W ~ 10) in a uniform field and launches torsional
-- Alfven waves. A linear taper over r0 < r < r1 smooths the edge of the disk, as in the Newtonian
-- rotor of Toth (2000). The HLLD flux and the GLM correction, copy boundaries. The DG twin of
-- moments/creg/rt_sr_mhd_rotor.c.
--
-- Figures of merit (serendipity p1, 100 x 100 cells, 257 steps): D lies in [0.431, 7.48] and the
-- largest |B| is 2.51; the mean |div B| dx/|B|, with central differences of the cell averages, is
-- 4.7e-3 and |psi| stays below 0.027; D and tau change by less than 6e-10 of their initial values.
-- Against the twin at 400 x 400 cells, averaged to this grid, the L1 differences of D, S, tau and B
-- are 0.25, 0.32, 0.12 and 0.11 (the twin at 200 x 200 cells: 0.14, 0.21, 0.082 and 0.061): the
-- radius of the disk is 10 cells here and the taper of its rim 1.5 cells. This Lua run differs
-- from the C twin (vlasov/creg/rt_dg_sr_mhd_rotor_2x.c) by 7.6e-4 of the largest value of the
-- conserved state (1.3e-3 for the primitive variables): the two inputs round the initial condition
-- differently, and the run amplifies the difference.

local Vlasov = G0.Vlasov
local SrMHD = G0.Vlasov.Eq.SrMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
rho_in = 10.0 -- Fluid mass density (disk, rest frame).
rho_out = 1.0 -- Fluid mass density (ambient, rest frame).
p = 1.0 -- Fluid pressure.
omega = 9.95 -- Angular velocity of the disk.
r0 = 0.1 -- Radius of the disk.
r1 = 0.115 -- Outer radius of the taper.
B0 = 1.0 -- Magnetic field strength (x-direction).

-- Simulation parameters.
Nx = 100 -- Cell count (x-direction).
Ny = 100 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.0 -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
glm_alpha = 0.4 -- Damping of the GLM correction potential.

t_end = 0.4 -- Final simulation time.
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
      local rho = rho_out -- Fluid mass density (rest frame).
      local vx, vy, vz = 0.0, 0.0, 0.0 -- Fluid velocity.
      if r < r0 then
        rho = rho_in
        vx = -omega * y
        vy = omega * x
      elseif r < r1 then
        local f = (r1 - r) / (r1 - r0) -- Linear taper between the disk and the ambient fluid.
        rho = rho_out + (rho_in - rho_out) * f
        vx = -f * omega * r0 * y / r
        vy = f * omega * r0 * x / r
      end

      local W = 1.0 / math.sqrt(1.0 - (vx * vx + vy * vy + vz * vz)) -- Lorentz factor.
      local ux, uy, uz = W * vx, W * vy, W * vz -- Four-velocity (spatial part).

      -- D, S, tau, B and the correction potential: the field along x.
      return SrMHD.consVars(sr_mhd, rho, p / rho, ux, uy, uz, B0, 0.0, 0.0, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (y-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
