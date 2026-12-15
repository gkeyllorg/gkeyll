-- Michel's transonic accretion onto a Schwarzschild black hole of mass M = 1 for the general
-- relativistic Euler equations of an ideal gas, gas_gamma = 5/3, with the DG solver (2x, polynomial
-- order 1, positivity limiter, geometric source inside each stage) and the Lax flux with the
-- largest speed in the curved coordinates, on a grid mapped (mapc2p) into the cylindrical chart
-- (R, Z) of Kerr-Schild coordinates, with r = sqrt(R^2 + Z^2) (alpha = (1 + 2M/r)^(-1/2), beta^R =
-- 2M R/(r (r + 2M)), beta^Z = 2M Z/(r (r + 2M)) and dl^2 = dR^2 + dZ^2 + R^2 dphi^2 + (2M/r) dr^2,
-- so sqrt(gamma) = R sqrt(1 + 2M/r)).
-- Stationary spherical flow conserves r^2 rho u^r = -Mdot and h u_t = -B, with u_t^2 = 1 - 2M/r +
-- (u^r)^2 and p = K rho^gas_gamma; the sonic point is at r = 20 (u^2 = M/(2r), cs^2 = u^2/(1 -
-- 3u^2) there) with rest-mass density 1, and the flow is supersonic inside it: the state at r is
-- the root rho below the sonic density of that radius of (B/h)^2 - Mdot^2/(rho^2 r^4) - (1 - 2M/r)
-- (bisection).
-- The map takes the computational square (xi, eta) in [0, 1]^2, along the ray at the polar angle
-- theta = pi (1 - eta), to the radius r_in (rho_out/r_in)^xi, with rho_out the distance along the
-- ray to the curve R^8 + Z^8 = L^8: the inner edge xi = 0 is the circle r = r_in = 1.8, inside the
-- horizon (r = 2), and the outer edge xi = 1 is the square of half width L = 10 with rounded
-- corners. The edges eta = 0 and 1 are the axis; at the inner edge every characteristic leaves
-- (copy), and the outer edge holds the exact state (fixed function); to t = 20.
-- The state is sqrt(gamma) [D, S_R, S_Z, S_phi, tau], momentum index down in the basis of the chart
-- (S_R = S_r R/r and S_Z = S_r Z/r for the radial flow). Variant of rt_dg_gr_euler_sph_michel_2x on
-- a grid mapped into the cylindrical chart.
-- At t = 20 the L1 difference between the cell averages and those of frame 0, over the L1 norm of
-- the latter (weights d xi d eta), is 1.0e-3 (sqrt(gamma) D), 2.7e-3 (sqrt(gamma) S_R), 3.2e-3
-- (sqrt(gamma) S_Z) and 1.4e-3 (sqrt(gamma) tau), and 4.1e-3 for sqrt(gamma) D over the cells next
-- to the axis alone; with 64 x 32 cells the four figures are 2.1e-4, 5.9e-4, 7.4e-4 and 3.3e-4.
-- sqrt(gamma) S_phi stays 0.
--

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
pi = math.pi -- Pi.
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
r_in = 1.8 -- Radius of the inner edge (inside the horizon).
half_width = 10.0 -- Half width L of the outer edge, R^q + Z^q = L^q.
edge_exponent = 8.0 -- Exponent q of the outer edge (an even integer, for a smooth map).
r_sonic = 20.0 -- Sonic radius.
rho_sonic = 1.0 -- Rest-mass density at the sonic radius.
u2_sonic = mass_bh / (2.0 * r_sonic) -- Square of the four-velocity u^r at the sonic radius.
cs2_sonic = u2_sonic / (1.0 - 3.0 * u2_sonic) -- Square of the sound speed at the sonic radius.
kappa = cs2_sonic / (gas_gamma - cs2_sonic * gas_gamma / (gas_gamma - 1.0)) / rho_sonic ^ (gas_gamma - 1.0) -- Entropy constant K, p = K rho^gas_gamma.
mdot = r_sonic * r_sonic * rho_sonic * math.sqrt(u2_sonic) -- Mass flux, r^2 rho u^r = -mdot.
bern = (1.0 + gas_gamma / (gas_gamma - 1.0) * kappa * rho_sonic ^ (gas_gamma - 1.0)) * math.sqrt(1.0 - 3.0 * u2_sonic) -- Bernoulli constant, h u_t = -bern.

-- Simulation parameters.
Nxi = 32 -- Cell count (xi-direction).
Neta = 16 -- Cell count (eta-direction).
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
  local R, Z = xn[1], xn[2]
  local r = math.sqrt(R * R + Z * Z)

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

  -- Conserved state sqrt(gamma) [D, S_R, S_Z, S_phi, tau], with S_R = S_r R/r and S_Z = S_r Z/r
  -- and sqrt(gamma) = R sqrt(gamma_rr) in the cylindrical chart.
  local lorentz = 1.0 / math.sqrt(1.0 - grr * vr * vr)
  local rhw2 = (rho + gas_gamma / (gas_gamma - 1.0) * p) * lorentz * lorentz
  local sqrt_det = R * math.sqrt(grr)
  local s_r = rhw2 * grr * vr
  return sqrt_det * rho * lorentz, sqrt_det * s_r * R / r, sqrt_det * s_r * Z / r, 0.0, sqrt_det * (rhw2 - p - rho * lorentz)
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
  gr_euler = Vlasov.FluidSpecies.new {
    equation = gr_euler,

    -- Initial conditions function.
    init = evalInit,
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (xi-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
