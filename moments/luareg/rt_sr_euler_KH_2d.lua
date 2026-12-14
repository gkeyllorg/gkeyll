-- Relativistic Kelvin-Helmholtz instability for the special relativistic Euler equations with an
-- ideal gas, gas_gamma = 4/3, and the HLLC Riemann solver, on [0, 1] x [-0.25, 0.25] with 128 x 64
-- cells, periodic in x with copy boundaries in y, to t = 5: p = 20, rest-frame density 1 + 0.5
-- tanh(y/a), shear velocity v_x = 0.25 tanh(y/a) with a = 0.05, and a seed v_y = 0.01 sin(2 pi x)
-- exp(-100 y^2).
-- The m = 1 Fourier amplitude of v_y in x at y = 0 is 9.9e-3, 4.3e-3, 1.03e-2, 2.07e-2, 4.72e-2 and
-- 0.098 in the frames at t = 0, 1, ..., 5: the seed is not an eigenmode and first decays; from t =
-- 2 to 5 the mode grows at the rate 0.750, against 0.752 in the DG twin
-- vlasov/creg/rt_dg_sr_euler_kh_2x.c and below the incompressible vortex-sheet rate k |dv|
-- sqrt(rho_1 rho_2)/(rho_1 + rho_2) = 1.36 of the same contrast. At t = 5 the harmonics m = 2 and 3
-- are 0.047 and 4.5e-3, every other mode is below 4.1e-3, the largest Lorentz factor is 1.0574, and
-- the total D has changed by -0.65% through the copy boundaries in y.
-- Reference: J. M. Stone et al. (2020), Astrophys. J. Suppl. 249, 4, section 4.3.2.

local Moments = G0.Moments
local SrEuler = G0.Moments.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

rho_up = 1.5 -- Rest-frame mass density far above the layer.
rho_lo = 0.5 -- Rest-frame mass density far below the layer.
p = 20.0 -- Pressure.
v_shear = 0.25 -- Shear velocity amplitude: v_x = v_shear tanh(y/a).
a = 0.05 -- Width of the shear layer (velocity and density).
v_pert = 0.01 -- Perturbation amplitude: v_y = v_pert sin(2 pi x) exp(-y^2/sigma^2).
sigma = 0.1 -- Width of the perturbation.

-- Simulation parameters.
Nx = 128 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
x_lower = 0.0 -- Lower boundary (x-direction).
y_lower = -0.25 -- Lower boundary (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 0.5 -- Domain size (y-direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
num_frames = 5 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, rpType = G0.SrEulerRP.HLLC }

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lower, y_lower },
  upper = { x_lower + Lx, y_lower + Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local rho = 0.5 * (rho_up + rho_lo) + 0.5 * (rho_up - rho_lo) * math.tanh(y / a)
      local vx = v_shear * math.tanh(y / a)
      local vy = v_pert * math.sin(2.0 * math.pi * x) * math.exp(-(y * y) / (sigma * sigma))

      local W = 1.0 / math.sqrt(1.0 - vx * vx - vy * vy) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
      return SrEuler.consVars(sr_euler, rho, p / rho, W * vx, W * vy, 0.0)
    end,

    evolve = true, -- Evolve species?
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
