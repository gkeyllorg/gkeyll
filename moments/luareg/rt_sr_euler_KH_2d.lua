print(GKYL_OUT_PREFIX)

-- Relativistic Kelvin-Helmholtz instability for the special relativistic Euler equations with an ideal
-- gas, gas_gamma = 4/3, and the HLLC Riemann solver, on [0, 1] x [-0.25, 0.25] with 128 x 64 cells,
-- periodic in x, to t = 5: rest-frame density 1.5 (y > 0) and 0.5 (y < 0), p = 20, shear velocity
-- v_x = 0.25 tanh(100 y) and a seed v_y = sin(2 pi x) exp(-100 y^2)/400.
-- The largest |v_y| of the frames at t = 0, 1, 2, 3, 4, 5 is 2.49e-3, 1.99e-3, 1.79e-2, 0.119, 0.270
-- and 0.330: the mode grows by a factor of 60 from t = 1 to t = 3 and saturates. The largest Lorentz
-- factor reaches 1.12. The total D falls by 2.7% by t = 5, as the mixing layer reaches the copy
-- boundaries in y.
-- Reference: J. M. Stone et al. (2020), Astrophys. J. Suppl. 249, 4, section 4.3.2.

local Moments = G0.Moments
local SrEuler = G0.Moments.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

rho_up = 1.5 -- Rest-frame mass density (y > 0).
rho_lo = 0.5 -- Rest-frame mass density (y < 0).
p = 20.0 -- Pressure.
v_shear = 0.25 -- Shear velocity amplitude: v_x = v_shear tanh(y/a).
a = 0.01 -- Width of the shear layer.
v_pert = 1.0 / 400.0 -- Perturbation amplitude: v_y = v_pert sin(2 pi x) exp(-y^2/sigma^2).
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
  periodicDirs = { 1 }, -- Periodic directions (x-direction only).

  -- Fluid.
  fluid = Moments.Species.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local rho = rho_lo
      if y > 0.0 then
        rho = rho_up
      end
      local vx = v_shear * math.tanh(y / a)
      local vy = v_pert * math.sin(2.0 * math.pi * x) * math.exp(-(y * y) / (sigma * sigma))

      local W = 1.0 / math.sqrt(1.0 - vx * vx - vy * vy) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
      return SrEuler.consVars(sr_euler, rho, p / rho, W * vx, W * vy, 0.0)
    end,

    evolve = true, -- Evolve species?
    bcy = { G0.SpeciesBc.bcCopy, G0.SpeciesBc.bcCopy } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
