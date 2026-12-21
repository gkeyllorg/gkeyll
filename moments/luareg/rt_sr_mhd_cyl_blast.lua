-- Special relativistic MHD cylindrical blast wave (after Komissarov, MNRAS 303, 343 (1999), and
-- Del Zanna, Bucciantini & Londrillo, A&A 400, 397 (2003)): a hot cylinder expands into a cold,
-- magnetized medium; the field confines the explosion across it.

local Moments = G0.Moments
local SrMHD = G0.Moments.Eq.SrMHD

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
Nx = 200 -- Cell count (x-direction).
Ny = 200 -- Cell count (y-direction).
Lx = 12.0 -- Domain size (x-direction).
Ly = 12.0 -- Domain size (y-direction).
cfl_frac = 0.7 -- CFL coefficient (GLM with dimensional splitting: stable for <= 0.7).
-- Damping of the GLM correction potential: none. In SR MHD the cleaning moves the energy of the
-- gas, and with damping (any alpha > 0) the evacuated, magnetically dominated cavity reaches
-- inadmissible states after t ~ 1.5 (see gkyl_wv_sr_mhd.h).
glm_alpha = 0.0

t_end = 4.0 -- Final simulation time.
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

      -- Linear taper of density and pressure between the hot cylinder and the ambient medium.
      local f = 0.0
      if r < r0 then
        f = 1.0
      elseif r < r1 then
        f = (r1 - r) / (r1 - r0)
      end
      local rho = rho_out + (rho_in - rho_out) * f -- Fluid mass density (rest frame).
      local p = p_out + (p_in - p_out) * f -- Fluid pressure.
      local ux, uy = 0.0, 0.0 -- Four-velocity (spatial part).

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
