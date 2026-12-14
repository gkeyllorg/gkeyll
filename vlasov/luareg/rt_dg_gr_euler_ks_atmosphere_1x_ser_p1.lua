-- Static atmosphere outside the horizon for the general relativistic Euler equations of an ideal
-- gas, p = K rho^gas_gamma along the flow, gas_gamma = 5/3, with the DG solver (1x, polynomial
-- order 1, vertex positivity limiter, geometric source inside each stage) and the Lax flux with
-- the largest speed in the curved coordinates, on the slab through the x axis of a Schwarzschild
-- hole of mass M = 1 in Cartesian Kerr-Schild coordinates (the metric of the axis, independent of
-- y and z: with H = M/x, alpha = (1 + 2H)^(-1/2), beta^x = 2H/(1 + 2H), gamma_xx = 1 + 2H,
-- sqrt(-g) = 1). The gas is at rest with respect to the static observers (u^i = 0, v^x =
-- beta^x/alpha) with h sqrt(1 - 2M/x) uniform and p = K rho^gas_gamma; rho = 1, p = 0.1 at x = 10.
-- Domain [3, 10], 64 cells, both edges held (fixed function), to t = 20.
-- The state is sqrt(gamma) [D, S_x, S_y, S_z, tau], momentum index down. Variant of
-- rt_dg_gr_euler_ks_atmosphere_tetrad_1x with the other Riemann solver; DG twin of
-- moments/creg/rt_gr_euler_ks_atmosphere.c.
-- Figures of merit (64 cells, polynomial order 1, to t = 20): the cell averages of D differ from
-- the exact ones by 4.46e-3 in L1, relative to the L1 norm of the exact D; by the same measure S_x
-- 8.50e-3 and tau 5.02e-3. The finite-volume twin on the same 64 cells gives 2.33e-1 for D.

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
x_lo = 3.0 -- Lower edge.
x_up = 10.0 -- Upper edge.
rho_up = 1.0 -- Rest-mass density at the upper edge.
p_up = 0.1 -- Pressure at the upper edge.
kappa = p_up / rho_up ^ gas_gamma -- Entropy constant K, p = K rho^gas_gamma.
bern = (1.0 + gas_gamma / (gas_gamma - 1.0) * p_up / rho_up) * math.sqrt(1.0 - 2.0 * mass_bh / x_up) -- Constant h sqrt(1 - 2M/x).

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

-- Conserved state sqrt(gamma) [D, S_x, S_y, S_z, tau] of rho, p and v^x with gamma_xx = gxx.
local function consState(gxx, rho, p, vx)
  local lorentz = 1.0 / math.sqrt(1.0 - gxx * vx * vx)
  local rhw2 = (rho + gas_gamma / (gas_gamma - 1.0) * p) * lorentz * lorentz
  local sqrt_det = math.sqrt(gxx)
  return sqrt_det * rho * lorentz, sqrt_det * rhw2 * gxx * vx, 0.0, 0.0, sqrt_det * (rhw2 - p - rho * lorentz)
end

local function evalInit(t, xn)
  local x = xn[1]

  -- h sqrt(1 - 2M/x) = bern, p = K rho^gas_gamma; at rest with respect to the static observers.
  local h = bern / math.sqrt(1.0 - 2.0 * mass_bh / x)
  local rho = ((h - 1.0) * (gas_gamma - 1.0) / (gas_gamma * kappa)) ^ (1.0 / (gas_gamma - 1.0))
  local p = kappa * rho ^ gas_gamma
  local vx = axisEulerianVel(mass_bh, x, 0.0)
  local lapse, shift, gxx = axisMetric(mass_bh, x)
  return consState(gxx, rho, p, vx)
end

-- Fluid equations.
gr_euler = GREuler.new { gasGamma = gas_gamma, rpType = "lax" }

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
  gr_euler = Vlasov.FluidSpecies.new {
    equation = gr_euler,

    -- Initial conditions function.
    init = evalInit,
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
