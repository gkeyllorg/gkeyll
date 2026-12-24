-- Special relativistic MHD rotor (after Del Zanna, Bucciantini & Londrillo, A&A 400, 397
-- (2003)): a dense disk spins at a rim speed of 0.995 (W ~ 10) in a uniform field and launches
-- torsional Alfven waves. A linear taper over r0 < r < r1 smooths the edge of the disk, as in the
-- Newtonian rotor of Toth (2000).
--
-- The HLLD solution of this test amplifies round-off: its initial states and those of its C twin,
-- which differ by 8e-15, end up to 4.5% apart in D in a cell (6e-5 in L1), where with HLL
-- a perturbation of 1e-14 grows to 1e-8 at most. HLLD switches between wave structures (its
-- degenerate rotational waves, and HLL where its solution is rejected), and with them the waves
-- that the limiter of each family compares.

local Moments = G0.Moments
local SrMHD = G0.Moments.Eq.SrMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

rho_in = 10.0 -- Fluid mass density (disk, rest frame).
rho_out = 1.0 -- Fluid mass density (ambient, rest frame).
p0 = 1.0 -- Fluid pressure.
omega = 9.95 -- Angular velocity of the disk.
r0 = 0.1 -- Radius of the disk.
r1 = 0.115 -- Outer radius of the taper.
B0 = 1.0 -- Magnetic field strength (x-direction).

-- Simulation parameters.
Nx = 200 -- Cell count (x-direction).
Ny = 200 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.0 -- Domain size (y-direction).
cfl_frac = 0.7 -- CFL coefficient (GLM with dimensional splitting: stable for <= 0.7).
glm_alpha = 0.4 -- Damping of the GLM correction potential.

t_end = 0.4 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: HLLD fluxes with GLM divergence cleaning (the defaults).
sr_mhd = SrMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = G0.SrMHDRP.HLLD,
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = glm_alpha
}

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -0.5 * Lx, -0.5 * Ly },
  upper = { 0.5 * Lx, 0.5 * Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  sr_mhd = Moments.Species.new {
    equation = sr_mhd,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      local r = math.sqrt(x * x + y * y)

      local rho = rho_out -- Fluid mass density (rest frame).
      local vx, vy = 0.0, 0.0 -- Fluid velocity (x- and y-directions).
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
      local p = p0 -- Fluid pressure.

      local W = 1.0 / math.sqrt(1.0 - (vx * vx + vy * vy)) -- Lorentz factor.
      local ux, uy = W * vx, W * vy -- Four-velocity (spatial part).

      -- D, S, tau, B and the correction potential.
      return SrMHD.consVars(sr_mhd, rho, p / rho, ux, uy, 0.0, B0, 0.0, 0.0, 0.0)
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
