-- Simple sound wave of finite amplitude for the general relativistic Euler equations of an ideal
-- gas, p = K rho^gas_gamma along the flow, gas_gamma = 5/3, with the finite-volume solver (1x,
-- geometric source in two half steps around the hyperbolic update) and the Lax flux with the
-- largest speed in the curved coordinates, on the Minkowski spacetime: rho = rho0 (1 + 0.1 sin(2
-- pi x)), p = K rho^gas_gamma, with atanh(v_x) - (2/sqrt(gas_gamma - 1)) atanh(c_s/sqrt(gas_gamma
-- - 1)), the Riemann invariant of the left-going characteristics, uniform, so the wave moves to
-- the right only; rho0 = p0 = 1, one wavelength in a periodic domain of 64 cells, to t = 1/c_s0,
-- one sound-crossing time of the gas at rest (c_s0 = 0.690). Exact: rho and v_x are constant along
-- x = x0 + lambda_+(x0) t, lambda_+ = (v_x + c_s)/(1 + v_x c_s), until the wave breaks at t =
-- 3.65.
-- The state is sqrt(gamma) [D, S_x, S_y, S_z, tau], momentum index down. Variant of
-- rt_gr_euler_sound_wave_tetrad with the other Riemann solver; Finite-volume twin of
-- vlasov/creg/rt_dg_gr_euler_sound_wave_1x.c.
-- Figures of merit (64 cells, to t = 1/c_s0): the cell averages of D differ from the exact ones by
-- 3.01e-2 in L1, relative to the L1 norm of the wave (D minus its mean); by the same measure S_x
-- 6.73e-2 and tau 7.05e-2.

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
rho0 = 1.0 -- Rest-mass density of the gas at rest.
p0 = 1.0 -- Pressure of the gas at rest.
amp = 0.1 -- Relative amplitude of the rest-mass density.
kappa = p0 / rho0 ^ gas_gamma -- Entropy constant K, p = K rho^gas_gamma.
cs0 = math.sqrt(gas_gamma * p0 / (rho0 + gas_gamma / (gas_gamma - 1.0) * p0)) -- Sound speed of the gas at rest.
Lx = 1.0 -- Domain size (x-direction).

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = Lx / cs0 -- Final simulation time (one sound-crossing time of the gas at rest).
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Conserved state sqrt(gamma) [D, S_x, S_y, S_z, tau] of rho, p and v^x with gamma_xx = gxx.
local function consState(gxx, rho, p, vx)
  local lorentz = 1.0 / math.sqrt(1.0 - gxx * vx * vx)
  local rhw2 = (rho + gas_gamma / (gas_gamma - 1.0) * p) * lorentz * lorentz
  local sqrt_det = math.sqrt(gxx)
  return sqrt_det * rho * lorentz, sqrt_det * rhw2 * gxx * vx, 0.0, 0.0, sqrt_det * (rhw2 - p - rho * lorentz)
end

-- Riemann invariant term (2/sqrt(gas_gamma - 1)) atanh(c_s/sqrt(gas_gamma - 1)) of rho.
local function riemannPhi(rho)
  local p = kappa * rho ^ gas_gamma
  local cs = math.sqrt(gas_gamma * p / (rho + gas_gamma / (gas_gamma - 1.0) * p))
  local a = math.sqrt(gas_gamma - 1.0)
  return 1.0 / a * math.log((a + cs) / (a - cs))
end

local function evalInit(t, xn)
  local x = xn[1]

  -- Right-going simple wave: atanh(v_x) - riemannPhi(rho) is uniform.
  local rho = rho0 * (1.0 + amp * math.sin(2.0 * math.pi * x / Lx))
  local p = kappa * rho ^ gas_gamma
  local vx = math.tanh(riemannPhi(rho) - riemannPhi(rho0))
  return consState(1.0, rho, p, vx)
end

-- Fluid equations.
-- The spacetime is Minkowski (no black-hole parameters).
gr_euler = GREuler.new { gasGamma = gas_gamma, rpType = "lax" }

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Spacetime.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.Minkowski.new { },
  },

  -- Fluid.
  gr_euler = Moments.Species.new {
    equation = gr_euler,

    -- Initial conditions function.
    init = evalInit,

    evolve = true, -- Evolve species?
  },
}

-- Run application.
momentApp:run()
