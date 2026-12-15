-- Transonic spherical accretion onto a Schwarzschild black hole of mass M = 1 for the general
-- relativistic Euler equations of an ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma =
-- 4/3, with the DG solver (2x, polynomial order 1, positivity limiter, geometric source inside each
-- stage) and the Lax flux with the largest speed in the curved coordinates, on a grid mapped
-- (mapc2p) into the cylindrical chart (R, Z) of Kerr-Schild coordinates, with r = sqrt(R^2 + Z^2)
-- (alpha = (1 + 2M/r)^(-1/2), beta^R = 2M R/(r (r + 2M)), beta^Z = 2M Z/(r (r + 2M)) and dl^2 =
-- dR^2 + dZ^2 + R^2 dphi^2 + (2M/r) dr^2, so sqrt(gamma) = R sqrt(1 + 2M/r)).
-- With n = e^(1/gas_gamma), stationary spherical flow conserves r^2 n u^r = -Ndot and n^(gas_gamma
-- - 1) u_t = -B, with u_t^2 = 1 - 2M/r + (u^r)^2 (the flow of F. C. Michel (1972), "Accretion of
-- matter by condensed objects", Astrophysics and Space Science 15 (1): 153-160, for this gas). The
-- sound speed is sqrt(gas_gamma - 1), so the sonic point, where (u^r)^2 = M/(2r) = (gas_gamma -
-- 1)/(3 gas_gamma - 2), is at r = 3M for every accretion rate; e = 1 there, and the flow is
-- subsonic outside it and supersonic inside: the state at r is the root n of (B/n^(gas_gamma -
-- 1))^2 - Ndot^2/(n^2 r^4) - (1 - 2M/r) above the sonic value of that radius for r > 3M and below
-- it for r < 3M (bisection).
-- The map takes the computational square (xi, eta) in [0, 1]^2, along the ray at the polar angle
-- theta = pi (1 - eta), to the radius r_in (rho_out/r_in)^xi, with rho_out the distance along the
-- ray to the curve R^8 + Z^8 = L^8: the inner edge xi = 0 is the circle r = r_in = 1.8, inside the
-- horizon (r = 2), and the outer edge xi = 1 is the square of half width L = 10 with rounded
-- corners. The edges eta = 0 and 1 are the axis; at the inner edge every characteristic leaves
-- (copy), and the outer edge holds the exact state (fixed function); to t = 60.
-- The state is sqrt(gamma) [E, S_R, S_Z, S_phi], momentum index down in the basis of the chart (S_R
-- = S_r R/r and S_Z = S_r Z/r for the radial flow). Variant of
-- rt_dg_gr_ultra_rel_euler_sph_michel_2x on a grid mapped into the cylindrical chart.
-- At t = 60 the L1 difference between the cell averages and those of frame 0, over the L1 norm of
-- the latter (weights d xi d eta), is 3.8e-4 (sqrt(gamma) E), 1.9e-3 (sqrt(gamma) S_R) and 3.4e-3
-- (sqrt(gamma) S_Z), and 2.5e-3 for sqrt(gamma) E over the cells next to the axis alone; with
-- 64 x 32 cells the three figures are 7.1e-5, 2.8e-4 and 4.8e-4. sqrt(gamma) S_phi stays 0.
--

local Vlasov = G0.Vlasov
local GRUltraRelEuler = G0.Vlasov.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
pi = math.pi -- Pi.
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
r_in = 1.8 -- Radius of the inner edge (inside the horizon).
half_width = 10.0 -- Half width L of the outer edge, R^q + Z^q = L^q.
edge_exponent = 8.0 -- Exponent q of the outer edge (an even integer, for a smooth map).
e_sonic = 1.0 -- Rest-frame energy density at the sonic radius.
u2_sonic = (gas_gamma - 1.0) / (3.0 * gas_gamma - 2.0) -- Square of the four-velocity u^r at the sonic radius.
r_sonic = mass_bh / (2.0 * u2_sonic) -- Sonic radius.
n_sonic = e_sonic ^ (1.0 / gas_gamma) -- n = e^(1/gas_gamma) at the sonic radius.
ndot = r_sonic * r_sonic * n_sonic * math.sqrt(u2_sonic) -- Flux of n, r^2 n u^r = -ndot.
bern = n_sonic ^ (gas_gamma - 1.0) * math.sqrt(1.0 - 3.0 * u2_sonic) -- Bernoulli constant, n^(gas_gamma - 1) u_t = -bern.

-- Simulation parameters.
Nxi = 32 -- Cell count (xi-direction).
Neta = 16 -- Cell count (eta-direction).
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
  local R, Z = xn[1], xn[2]
  local r = math.sqrt(R * R + Z * Z)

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

  -- Conserved state sqrt(gamma) [E, S_R, S_Z, S_phi], with S_R = S_r R/r and S_Z = S_r Z/r and
  -- sqrt(gamma) = R sqrt(gamma_rr) in the cylindrical chart.
  local sqrt_det = R * math.sqrt(grr)
  local s_r = gas_gamma * e * lorentz * ur_cov
  return sqrt_det * (gas_gamma * e * lorentz * lorentz - (gas_gamma - 1.0) * e), sqrt_det * s_r * R / r, sqrt_det * s_r * Z / r, 0.0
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
  cells = { Nxi, Neta },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Geometry: the chart, the mapping of the grid and the kind of its edges.
  geometry = Vlasov.Geometry.new {
    chart = "cylindrical",

    -- Computational coordinates (xi, eta) in [0, 1]^2 to the coordinates (R, Z) of the chart, on the
    -- ray at the polar angle theta = pi (1 - eta) from the Z axis (eta = 0 on the negative Z axis, so
    -- that the map keeps the orientation), at the radius r_in (rho_out/r_in)^xi, with rho_out =
    -- L (sin^q(theta) + cos^q(theta))^(-1/q) the distance along the ray to the curve R^q + Z^q = L^q.
    -- The edge xi = 0 is the circle r = r_in and the edge xi = 1 the half of that curve with R >= 0,
    -- the square |R|, |Z| <= L with rounded corners.
    mapc2p = function (t, xc)
      local theta = pi * (1.0 - xc[2])
      local sin_th, cos_th = math.sin(theta), math.cos(theta)
      local q = edge_exponent
      local rho_out = half_width / (sin_th ^ q + cos_th ^ q) ^ (1.0 / q)
      local rho = r_in * (rho_out / r_in) ^ xc[1]
      return rho * sin_th, rho * cos_th
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- xi-direction.
      { lower = G0.Topology.Axis, upper = G0.Topology.Axis }, -- eta-direction.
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
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (xi-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
