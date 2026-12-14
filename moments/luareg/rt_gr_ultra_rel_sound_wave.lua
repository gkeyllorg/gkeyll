-- Simple sound wave of finite amplitude for the general relativistic Euler equations of an
-- ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma = 4/3, with the finite-volume solver
-- (1x, geometric source in two half steps around the hyperbolic update) and the Lax flux with the
-- largest speed in the curved coordinates, on the Minkowski spacetime: e = e0 (1 + 0.1 sin(2 pi
-- x)) with v_x = tanh((c_s/gas_gamma) ln(e/e0)), for which atanh(v_x) - (c_s/gas_gamma) ln(e), the
-- Riemann invariant of the left-going characteristics, is uniform, so the wave moves to the right
-- only; one wavelength in a periodic domain of 64 cells, to t = 1/c_s, one sound-crossing time
-- (c_s = 0.57735). Exact: e and v_x are constant along x = x0 + lambda_+(x0) t, lambda_+ = (v_x +
-- c_s)/(1 + v_x c_s), until the wave breaks at t = 5.45.
-- The state is sqrt(gamma) [E, S_x, S_y, S_z], momentum index down. Variant of
-- rt_gr_ultra_rel_sound_wave_tetrad with the other Riemann solver; Finite-volume twin of
-- vlasov/creg/rt_dg_gr_ultra_rel_euler_sound_wave_1x.c.
-- Figures of merit (64 cells, to t = 1/c_s): the cell averages of E differ from the exact ones by
-- 2.85e-2 in L1, relative to the L1 norm of the wave (E minus its mean); by the same measure S_x
-- 1.61e-2.

local Moments = G0.Moments
local GRUltraRelEuler = G0.Moments.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
e0 = 1.0 -- Rest-frame energy density of the gas at rest.
amp = 0.1 -- Relative amplitude of the rest-frame energy density.
cs = math.sqrt(gas_gamma - 1.0) -- Sound speed.
Lx = 1.0 -- Domain size (x-direction).

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = Lx / cs -- Final simulation time (one sound-crossing time).
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Conserved state sqrt(gamma) [E, S_x, S_y, S_z] of e, p and v^x with gamma_xx = gxx.
local function consState(gxx, e, p, vx)
  local lorentz = 1.0 / math.sqrt(1.0 - gxx * vx * vx)
  local ew2 = (e + p) * lorentz * lorentz
  local sqrt_det = math.sqrt(gxx)
  return sqrt_det * (ew2 - p), sqrt_det * ew2 * gxx * vx, 0.0, 0.0
end

local function evalInit(t, xn)
  local x = xn[1]

  -- Right-going simple wave: atanh(v_x) - (c_s/gas_gamma) ln(e) is uniform.
  local e = e0 * (1.0 + amp * math.sin(2.0 * math.pi * x / Lx))
  local vx = math.tanh(cs / gas_gamma * math.log(e / e0))
  return consState(1.0, e, (gas_gamma - 1.0) * e, vx)
end

-- Fluid equations.
-- The spacetime is Minkowski (no black-hole parameters).
gr_ultra_rel_euler = GRUltraRelEuler.new { gasGamma = gas_gamma, rpType = "lax" }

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
  gr_ultra_rel_euler = Moments.Species.new {
    equation = gr_ultra_rel_euler,

    -- Initial conditions function.
    init = evalInit,

    evolve = true, -- Evolve species?
  },
}

-- Run application.
momentApp:run()
