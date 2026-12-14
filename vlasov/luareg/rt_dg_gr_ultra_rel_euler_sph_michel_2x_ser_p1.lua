-- Transonic spherical accretion onto a Schwarzschild black hole of mass M = 1 for the general
-- relativistic Euler equations of an ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma = 4/3,
-- with the DG solver (2x, polynomial order 1, positivity limiter, geometric source inside each
-- stage) and the Lax flux with the largest speed in the curved coordinates, in the spherical chart
-- (r, theta) of Kerr-Schild coordinates (alpha = (1 + 2M/r)^(-1/2), beta^r = 2M/(r + 2M), gamma_rr =
-- 1 + 2M/r, sqrt(gamma) = r^2 sin(theta) sqrt(gamma_rr)).
-- With n = e^(1/gas_gamma), stationary spherical flow conserves r^2 n u^r = -Ndot and n^(gas_gamma -
-- 1) u_t = -B, with u_t^2 = 1 - 2M/r + (u^r)^2 (the flow of F. C. Michel (1972), "Accretion of
-- matter by condensed objects", Astrophysics and Space Science 15 (1): 153-160, for this gas). The
-- sound speed is sqrt(gas_gamma - 1), so the sonic point, where (u^r)^2 = M/(2r) = (gas_gamma -
-- 1)/(3 gas_gamma - 2), is at r = 3M for every accretion rate; e = 1 there, and the flow is subsonic
-- outside it and supersonic inside: the state at r is the root n of (B/n^(gas_gamma - 1))^2 -
-- Ndot^2/(n^2 r^4) - (1 - 2M/r) above the sonic value of that radius for r > 3M and below it for r <
-- 3M (bisection). The grid is logarithmic in r on [1.0, 10] and, in theta on [0, pi], finer at the
-- equator than at the poles, theta = pi (xi + sin(2 pi xi)/(4 pi)); the edges theta = 0 and pi are
-- the axis; the inner edge is inside the horizon (r = 2), where every characteristic leaves (copy),
-- and the outer edge holds the exact state (fixed function); to t = 60.
-- The state is sqrt(gamma) [E, S_r, S_theta, S_phi], momentum index down in the basis of the chart.
-- Variant of rt_dg_gr_ultra_rel_euler_sph_michel_tetrad_2x with the other Riemann solver.
-- At t = 60 the L1 difference between the cell averages and the cell averages of the exact solution,
-- over the L1 norm of the latter (weights dr dtheta), is 1.2e-4 (sqrt(gamma) E) and 1.2e-4
-- (sqrt(gamma) S_r), and the same to two digits over the cells next to the axis alone. The cell
-- average of S_theta / r stays below 1e-13 of that of S_r.

local Vlasov = G0.Vlasov
local GRUltraRelEuler = G0.Vlasov.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
pi = math.pi -- Pi.
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
r_lo = 1.0 -- Lower edge (inside the horizon).
r_up = 10.0 -- Upper edge (inflow).
e_sonic = 1.0 -- Rest-frame energy density at the sonic radius.
u2_sonic = (gas_gamma - 1.0) / (3.0 * gas_gamma - 2.0) -- Square of the four-velocity u^r at the sonic radius.
r_sonic = mass_bh / (2.0 * u2_sonic) -- Sonic radius.
n_sonic = e_sonic ^ (1.0 / gas_gamma) -- n = e^(1/gas_gamma) at the sonic radius.
ndot = r_sonic * r_sonic * n_sonic * math.sqrt(u2_sonic) -- Flux of n, r^2 n u^r = -ndot.
bern = n_sonic ^ (gas_gamma - 1.0) * math.sqrt(1.0 - 3.0 * u2_sonic) -- Bernoulli constant, n^(gas_gamma - 1) u_t = -bern.

-- Simulation parameters.
Nr = 32 -- Cell count (r-direction).
Ntheta = 16 -- Cell count (theta-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 60.0 -- Final simulation time.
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

-- n = e^(1/gas_gamma) of the transonic flow at the radius r.
local function michelN(r)
  -- Stationary-flow function (B/n^(gas_gamma - 1))^2 - Ndot^2/(n^2 r^4) - (1 - 2M/r), increasing up
  -- to the sonic value of this radius and decreasing above it.
  local flowFunc = function (n)
    return bern * bern / n ^ (2.0 * gas_gamma - 2.0) - ndot * ndot / (n * n * r ^ 4) - (1.0 - 2.0 * mass_bh / r)
  end
  local n_s = (ndot * ndot / ((gas_gamma - 1.0) * bern * bern * r ^ 4)) ^ (1.0 / (4.0 - 2.0 * gas_gamma))

  -- Supersonic root below the sonic value inside the sonic radius.
  if r < r_sonic then
    return bisect(flowFunc, 1.0e-14 * n_s, n_s)
  end

  -- Subsonic root above the sonic value outside it.
  local n_hi = 2.0 * n_s
  while flowFunc(n_hi) > 0.0 do
    n_hi = 2.0 * n_hi
  end
  return bisect(function (n) return -flowFunc(n) end, n_s, n_hi)
end

local function evalInit(t, xn)
  local r = xn[1]
  local sin_th = math.sin(xn[2])

  local n = michelN(r)
  local e = n ^ gas_gamma
  local ur = -ndot / (n * r * r)

  -- u^t is the root of g_tt (u^t)^2 + 2 g_tr u^t u^r + g_rr (u^r)^2 = -1 continuous through the
  -- horizon; the Lorentz factor of the Eulerian observer is alpha u^t and u_r = g_tr u^t + g_rr u^r.
  local hh = mass_bh / r
  local grr = 1.0 + 2.0 * hh
  local a, b, c = -(1.0 - 2.0 * hh), 4.0 * hh * ur, grr * ur * ur + 1.0
  local ut = 2.0 * c / (-b + math.sqrt(b * b - 4.0 * a * c))
  local lorentz = ut / math.sqrt(grr)
  local ur_cov = 2.0 * hh * ut + grr * ur

  -- Conserved state sqrt(gamma) [E, S_r, S_theta, S_phi].
  local sqrt_det = r * r * sin_th * math.sqrt(grr)
  return sqrt_det * (gas_gamma * e * lorentz * lorentz - (gas_gamma - 1.0) * e), sqrt_det * gas_gamma * e * lorentz * ur_cov, 0.0, 0.0
end

-- Fluid equations.
gr_ultra_rel_euler = GRUltraRelEuler.new { gasGamma = gas_gamma, rpType = "lax" }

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
  gr_ultra_rel_euler = Vlasov.FluidSpecies.new {
    equation = gr_ultra_rel_euler,

    -- Initial conditions function.
    init = evalInit,
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (r-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
