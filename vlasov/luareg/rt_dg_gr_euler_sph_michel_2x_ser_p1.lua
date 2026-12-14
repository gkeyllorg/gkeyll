-- Michel's transonic accretion onto a Schwarzschild black hole of mass M = 1 for the general
-- relativistic Euler equations of an ideal gas, gas_gamma = 5/3, with the DG solver (2x, polynomial
-- order 1, positivity limiter, geometric source inside each stage) and the Lax flux with the largest
-- speed in the curved coordinates, in the spherical chart (r, theta) of Kerr-Schild coordinates
-- (alpha = (1 + 2M/r)^(-1/2), beta^r = 2M/(r + 2M), gamma_rr = 1 + 2M/r, sqrt(gamma) = r^2
-- sin(theta) sqrt(gamma_rr)).
-- Stationary spherical flow conserves r^2 rho u^r = -Mdot and h u_t = -B, with u_t^2 = 1 - 2M/r +
-- (u^r)^2 and p = K rho^gas_gamma; the sonic point is at r = 20 (u^2 = M/(2r), cs^2 = u^2/(1 - 3u^2)
-- there) with rest-mass density 1, and the flow is supersonic inside it: the state at r is the root
-- rho below the sonic density of that radius of (B/h)^2 - Mdot^2/(rho^2 r^4) - (1 - 2M/r)
-- (bisection). The grid is logarithmic in r on [1, 10] and, in theta on [0, pi], finer at the
-- equator than at the poles, theta = pi (xi + sin(2 pi xi)/(4 pi)); the edges theta = 0 and pi are
-- the axis; the inner edge is inside the horizon (r = 2), where every characteristic leaves (copy),
-- and the outer edge holds the exact state (fixed function); to t = 20.
-- The state is sqrt(gamma) [D, S_r, S_theta, S_phi, tau], momentum index down in the basis of the
-- chart. Variant of rt_dg_gr_euler_sph_michel_tetrad_2x with the other Riemann solver.
-- At t = 20 the L1 difference between the cell averages and the cell averages of the exact solution,
-- over the L1 norm of the latter (weights dr dtheta), is 4.1e-4 (sqrt(gamma) D), 7.2e-4 (sqrt(gamma)
-- S_r) and 4.0e-4 (sqrt(gamma) tau), and the same to two digits over the cells next to the axis
-- alone. The cell average of S_theta / r stays below 1e-13 of that of S_r.

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
pi = math.pi -- Pi.
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
r_lo = 1.0 -- Lower edge (inside the horizon).
r_up = 10.0 -- Upper edge (inflow).
r_sonic = 20.0 -- Sonic radius.
rho_sonic = 1.0 -- Rest-mass density at the sonic radius.
u2_sonic = mass_bh / (2.0 * r_sonic) -- Square of the four-velocity u^r at the sonic radius.
cs2_sonic = u2_sonic / (1.0 - 3.0 * u2_sonic) -- Square of the sound speed at the sonic radius.
kappa = cs2_sonic / (gas_gamma - cs2_sonic * gas_gamma / (gas_gamma - 1.0)) / rho_sonic ^ (gas_gamma - 1.0) -- Entropy constant K, p = K rho^gas_gamma.
mdot = r_sonic * r_sonic * rho_sonic * math.sqrt(u2_sonic) -- Mass flux, r^2 rho u^r = -mdot.
bern = (1.0 + gas_gamma / (gas_gamma - 1.0) * kappa * rho_sonic ^ (gas_gamma - 1.0)) * math.sqrt(1.0 - 3.0 * u2_sonic) -- Bernoulli constant, h u_t = -bern.

-- Simulation parameters.
Nr = 32 -- Cell count (r-direction).
Ntheta = 16 -- Cell count (theta-direction).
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

-- Rest-mass density of the supersonic branch of the flow at the radius r.
local function michelRho(r)
  -- Minus the sonic function Mdot^2/(rho^2 r^4) - c_s^2 (B/h)^2, increasing through the sonic density.
  local minusSonic = function (rho)
    local h = enthalpy(rho)
    local cs2 = gas_gamma * kappa * rho ^ (gas_gamma - 1.0) / h
    return cs2 * bern * bern / (h * h) - mdot * mdot / (rho * rho * r ^ 4)
  end
  -- Sonic density of this radius.
  local rho_hi, rho_lo = rho_sonic, rho_sonic
  while minusSonic(rho_hi) < 0.0 do
    rho_hi = 2.0 * rho_hi
  end
  while minusSonic(rho_lo) > 0.0 do
    rho_lo = 0.5 * rho_lo
  end
  local rho_s = bisect(minusSonic, rho_lo, rho_hi)

  -- Supersonic root below the sonic density.
  local flowFunc = function (rho)
    local h = enthalpy(rho)
    return bern * bern / (h * h) - mdot * mdot / (rho * rho * r ^ 4) - (1.0 - 2.0 * mass_bh / r)
  end
  return bisect(flowFunc, 1.0e-14 * rho_s, rho_s)
end

local function evalInit(t, xn)
  local r = xn[1]
  local sin_th = math.sin(xn[2])

  local rho = michelRho(r)
  local p = kappa * rho ^ gas_gamma
  local ur = -mdot / (rho * r * r)

  -- Velocity v^r of the Eulerian observer: u^t is the root of g_tt (u^t)^2 + 2 g_tr u^t u^r +
  -- g_rr (u^r)^2 = -1 continuous through the horizon.
  local hh = mass_bh / r
  local grr = 1.0 + 2.0 * hh
  local a, b, c = -(1.0 - 2.0 * hh), 4.0 * hh * ur, grr * ur * ur + 1.0
  local ut = 2.0 * c / (-b + math.sqrt(b * b - 4.0 * a * c))
  local vr = (ur / ut + 2.0 * hh / grr) * math.sqrt(grr)

  -- Conserved state sqrt(gamma) [D, S_r, S_theta, S_phi, tau].
  local lorentz = 1.0 / math.sqrt(1.0 - grr * vr * vr)
  local rhw2 = (rho + gas_gamma / (gas_gamma - 1.0) * p) * lorentz * lorentz
  local sqrt_det = r * r * sin_th * math.sqrt(grr)
  return sqrt_det * rho * lorentz, sqrt_det * rhw2 * grr * vr, 0.0, 0.0, sqrt_det * (rhw2 - p - rho * lorentz)
end

-- Fluid equations.
gr_euler = GREuler.new { gasGamma = gas_gamma, rpType = "lax" }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0 },
  upper = { 1.0, 1.0 },
  cells = { Nr, Ntheta },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Geometry: the chart, the mapping of the grid and the kind of its edges.
  geometry = Vlasov.Geometry.new {
    chart = "spherical",

    -- Computational coordinates (xi, eta) in [0, 1]^2 to the coordinates of the chart: the radius
    -- r = r_lo (r_up/r_lo)^xi and the polar angle theta = pi (eta + sin(2 pi eta)/(4 pi)), finer at
    -- the equator than at the poles.
    mapc2pPos = {
      { pmap = function (t, xc) return r_lo * (r_up / r_lo) ^ xc[1] end },
      { pmap = function (t, xc) return pi * (xc[1] + 0.5 * math.sin(2.0 * pi * xc[1]) / (2.0 * pi)) end },
    },

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- r-direction.
      { lower = G0.Topology.Axis, upper = G0.Topology.Axis }, -- theta-direction.
    },
  },

  -- Spacetime: a black hole in Kerr-Schild coordinates.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0 },
  },

  -- Fluid.
  gr_euler = Vlasov.FluidSpecies.new {
    equation = gr_euler,

    -- Initial conditions function.
    init = evalInit,
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (r-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
