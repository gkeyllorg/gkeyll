-- Stationary supersonic inflow through the horizon for general relativistic ideal MHD (magnetized
-- Michel inflow), gas_gamma = 5/3, with the finite-volume solver (1x, geometric source in two half
-- steps around the hyperbolic update), on the slab through the x axis of a Schwarzschild hole of
-- mass M = 1 in Cartesian Kerr-Schild coordinates (H = M/x, alpha = (1 + 2H)^(-1/2), beta^x =
-- 2H/(1 + 2H), gamma_xx = 1 + 2H, sqrt(gamma) = (1 + 2H)^(1/2)). The gas is the stationary inflow
-- of rt_gr_euler_ks_inflow (upstream state at x = 10: rho = 1, p = 0.05, u^x = -0.4) and the field
-- is along the flow, sqrt(gamma) B^x = B0 = 0.2: without divergence, current or electric field, it
-- exerts no force, and the state is an exact stationary solution of GR MHD with psi = 0. Upstream,
-- the Alfven speed along the field (0.185) is below the sound speed (0.272), and both are below
-- the flow speed relative to the static observers (0.408; 0.227 relative to the infalling normal
-- observers of the chart): every characteristic enters at x = 10 and leaves at x = 1. Domain
-- [1, 10], 64 cells, held at the inflow edge (fixed function), copy at x = 1, to t = 20; HLL
-- fluxes with GLM cleaning (c_h set each step, no damping), whose correction potential is driven
-- by the variation of the lapse along the field (the source of gkyl_gr_mhd_source).
-- The state is sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], momentum index down, field
-- index up. Lua twin of creg/rt_gr_mhd_ks_inflow.c; finite-volume GR MHD twin of
-- rt_gr_euler_ks_inflow.
-- Figures of merit (64 cells, to t = 20): the cell averages of D differ from the exact ones by
-- 1.61e-3 in L1, relative to the L1 norm of the exact D; by the same measure S_x 2.93e-3, tau
-- 2.87e-3 and sqrt(gamma) B^x 6.19e-3; max |sqrt(gamma) psi| = 5.4e-3 (2.7e-2 B0), and S_y, S_z,
-- B^y, B^z stay zero. The errors halve with the cell count (128 cells: D 7.9e-4, B^x 3.13e-3),
-- as in rt_gr_euler_ks_inflow: the stationary state is kept only to first order, because the
-- source is split from a hyperbolic step whose second-order corrections do not see the variation
-- of the metric across the cell (the residual of one split step is proportional to dt).

local Moments = G0.Moments
local GRMHD = G0.Moments.Eq.GRMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
x_lo = 1.0 -- Lower edge (inside the horizon).
x_up = 10.0 -- Upper edge (inflow).
rho_up = 1.0 -- Rest-mass density at the upper edge.
p_up = 0.05 -- Pressure at the upper edge.
ux_up = -0.4 -- Four-velocity u^x at the upper edge.
mag0 = 0.2 -- Densitized field sqrt(gamma) B^x.
kappa = p_up / rho_up ^ gas_gamma -- Entropy constant K, p = K rho^gas_gamma.
mdot = -rho_up * ux_up -- Mass flux, rho u^x = -mdot.
bern = (1.0 + gas_gamma / (gas_gamma - 1.0) * p_up / rho_up) * math.sqrt(1.0 - 2.0 * mass_bh / x_up + ux_up * ux_up) -- Bernoulli constant, h u_t = -bern.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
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

-- Specific enthalpy of the gas on the adiabat at rest-mass density rho.
local function enthalpy(rho)
  return 1.0 + gas_gamma / (gas_gamma - 1.0) * kappa * rho ^ (gas_gamma - 1.0)
end

-- Minus the sonic function Mdot^2/rho^2 - c_s^2 (B/h)^2, increasing through the sonic density.
local function minusSonic(rho)
  local h = enthalpy(rho)
  local cs2 = gas_gamma * kappa * rho ^ (gas_gamma - 1.0) / h
  return cs2 * bern * bern / (h * h) - mdot * mdot / (rho * rho)
end

-- Sonic density: the first sign change of minusSonic above 1e-8 rho_up.
local rho_hi = rho_up
while minusSonic(rho_hi) < 0.0 do
  rho_hi = 2.0 * rho_hi
end
rho_sonic = bisect(minusSonic, 1.0e-8 * rho_up, rho_hi) -- Sonic density.

-- Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
local black_hole = Moments.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0, posX = 0.0, posY = 0.0, posZ = 0.0 }

-- Fluid equations: HLL fluxes with GLM cleaning (c_h set each step, no damping).
gr_mhd = GRMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = G0.SrMHDRP.HLL,
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = 0.0
}

local function evalInit(t, xn)
  local x = xn[1]

  -- Supersonic root below the sonic density.
  local inflowFunc = function(rho)
    local h = enthalpy(rho)
    return bern * bern / (h * h) - mdot * mdot / (rho * rho) - (1.0 - 2.0 * mass_bh / x)
  end
  local rho = bisect(inflowFunc, 1.0e-8 * rho_up, rho_sonic)
  local p = kappa * rho ^ gas_gamma
  local vx = axisEulerianVel(mass_bh, x, -mdot / rho)
  local lapse, shift, gxx = axisMetric(mass_bh, x)
  -- sqrt(gamma) [D, S_i, tau, B^i, psi]; on the axis gamma = diag(gxx, 1, 1).
  return GRMHD.consVars(gr_mhd, black_hole, x, 0.0, 0.0, rho, p, vx, 0.0, 0.0, mag0 / math.sqrt(gxx), 0.0, 0.0, 0.0)
end

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lo },
  upper = { x_up },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Spacetime.
  spacetime = Moments.Spacetime.new {
    metric = black_hole,
  },

  -- Fluid.
  gr_mhd = Moments.Species.new {
    equation = gr_mhd,

    -- Initial conditions function.
    init = evalInit,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
  },
}

-- Run application.
momentApp:run()
