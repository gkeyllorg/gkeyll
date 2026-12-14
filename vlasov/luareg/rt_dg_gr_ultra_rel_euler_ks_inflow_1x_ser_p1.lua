-- Stationary supersonic inflow through the horizon for the general relativistic Euler equations of
-- an ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma = 4/3, with the DG solver (1x,
-- polynomial order 1, vertex positivity limiter, geometric source inside each stage) and the Lax
-- flux with the largest speed in the curved coordinates, on the slab through the x axis of a
-- Schwarzschild hole of mass M = 1 in Cartesian Kerr-Schild coordinates (the metric of the axis,
-- independent of y and z: with H = M/x, alpha = (1 + 2H)^(-1/2), beta^x = 2H/(1 + 2H), gamma_xx =
-- 1 + 2H, sqrt(-g) = 1). With n = e^(1/gas_gamma), stationary flow conserves n u^x = -Ndot and
-- n^(gas_gamma - 1) u_t = -B, with u_t^2 = 1 - 2M/x + (u^x)^2; the state at x is the root n in (0,
-- n_s) of (B/n^(gas_gamma - 1))^2 - Ndot^2/n^2 - (1 - 2M/x), n_s the sonic value (bisection).
-- Upstream state at x = 10: e = 1, u^x = -0.8. The flow is supersonic everywhere and crosses the
-- horizon x = 2; domain [1, 10], 64 cells, held at the inflow edge (fixed function), copy at x = 1
-- (every characteristic leaves there), to t = 20.
-- The state is sqrt(gamma) [E, S_x, S_y, S_z], momentum index down. Variant of
-- rt_dg_gr_ultra_rel_euler_ks_inflow_tetrad_1x with the other Riemann solver; DG twin of
-- moments/creg/rt_gr_ultra_rel_ks_inflow.c.
-- Figures of merit (64 cells, polynomial order 1, to t = 20): the cell averages of E differ from
-- the exact ones by 1.72e-6 in L1, relative to the L1 norm of the exact E; by the same measure S_x
-- 2.26e-6. The finite-volume twin on the same 64 cells gives 1.78e-3 for E.

local Vlasov = G0.Vlasov
local GRUltraRelEuler = G0.Vlasov.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
x_lo = 1.0 -- Lower edge (inside the horizon).
x_up = 10.0 -- Upper edge (inflow).
e_up = 1.0 -- Rest-frame energy density at the upper edge.
ux_up = -0.8 -- Four-velocity u^x at the upper edge.
ndot = -e_up ^ (1.0 / gas_gamma) * ux_up -- Flux of n = e^(1/gas_gamma), n u^x = -ndot.
bern = e_up ^ ((gas_gamma - 1.0) / gas_gamma) * math.sqrt(1.0 - 2.0 * mass_bh / x_up + ux_up * ux_up) -- Bernoulli constant, n^(gas_gamma - 1) u_t = -bern.
n_sonic = ((gas_gamma - 1.0) * bern * bern / (ndot * ndot)) ^ (1.0 / (2.0 * gas_gamma - 4.0)) -- Sonic value of n.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Lapse, shift beta^x and gamma_xx on the slab through the x axis of a Schwarzschild hole of mass
-- m in Cartesian Kerr-Schild coordinates (H = m/x).
local function axisMetric(m, x)
  local hh = m / x
  local gxx = 1.0 + 2.0 * hh
  return 1.0 / math.sqrt(gxx), 2.0 * hh / gxx, gxx
end

-- Velocity v^x of the Eulerian observer for the four-velocity with u^x (u^y = u^z = 0): u^t is the
-- root of g_tt (u^t)^2 + 2 g_tx u^t u^x + g_xx (u^x)^2 = -1 continuous through the horizon.
local function axisEulerianVel(m, x, ux)
  local hh = m / x
  local a, b, c = -(1.0 - 2.0 * hh), 4.0 * hh * ux, (1.0 + 2.0 * hh) * ux * ux + 1.0
  local ut = 2.0 * c / (-b + math.sqrt(b * b - 4.0 * a * c))
  local lapse, shift, gxx = axisMetric(m, x)
  return (ux / ut + shift) / lapse
end

-- Root of an increasing function f in (lo, hi) by bisection.
local function bisect(f, lo, hi)
  for i = 1, 100 do
    local mid = 0.5 * (lo + hi)
    if f(mid) < 0.0 then
      lo = mid
    else
      hi = mid
    end
  end
  return 0.5 * (lo + hi)
end

-- Conserved state sqrt(gamma) [E, S_x, S_y, S_z] of e, p and v^x with gamma_xx = gxx.
local function consState(gxx, e, p, vx)
  local lorentz = 1.0 / math.sqrt(1.0 - gxx * vx * vx)
  local ew2 = (e + p) * lorentz * lorentz
  local sqrt_det = math.sqrt(gxx)
  return sqrt_det * (ew2 - p), sqrt_det * ew2 * gxx * vx, 0.0, 0.0
end

local function evalInit(t, xn)
  local x = xn[1]

  -- Supersonic root below the sonic value.
  local inflowFunc = function(n)
    local ht = n ^ (gas_gamma - 1.0)
    return bern * bern / (ht * ht) - ndot * ndot / (n * n) - (1.0 - 2.0 * mass_bh / x)
  end
  local n = bisect(inflowFunc, 1.0e-8 * e_up ^ (1.0 / gas_gamma), n_sonic)
  local e = n ^ gas_gamma
  local vx = axisEulerianVel(mass_bh, x, -ndot / n)
  local lapse, shift, gxx = axisMetric(mass_bh, x)
  return consState(gxx, e, (gas_gamma - 1.0) * e, vx)
end

-- Fluid equations.
gr_ultra_rel_euler = GRUltraRelEuler.new { gasGamma = gas_gamma, rpType = "lax" }

-- Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0 } }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lo },
  upper = { x_up },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  spacetime = spacetime,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  gr_ultra_rel_euler = Vlasov.FluidSpecies.new {
    equation = gr_ultra_rel_euler,

    -- Initial conditions function.
    init = evalInit,
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
