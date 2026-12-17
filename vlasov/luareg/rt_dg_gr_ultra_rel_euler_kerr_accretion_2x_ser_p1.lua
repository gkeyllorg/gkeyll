-- Stationary accretion of a stiff gas, p = e (gas_gamma = 2, sound speed 1), onto a Kerr black hole
-- of mass M = 1 and spin a = 0.9 at rest in the gas, for the general relativistic Euler equations of
-- an ultra-relativistic gas, p = (gas_gamma - 1) e, with the DG solver (2x, polynomial order 1,
-- positivity limiter, geometric source inside each stage) and the Lax flux with the largest speed in
-- the curved coordinates, in the spheroidal chart (r, theta) with parameter a: Kerr-Schild
-- coordinates in which the horizon is the surface r = r+ = M + sqrt(M^2 - a^2) = 1.4359, with phi
-- the coordinate of the symmetry.
-- Irrotational flow of this gas has a velocity potential, 2 sqrt(e) u_mu = d_mu psi, which obeys the
-- wave equation, and the stationary solution regular at the horizon is exact (C. Petrich, S. Shapiro
-- and S. Teukolsky (1988), "Accretion onto a moving black hole: an exact solution", Physical Review
-- Letters 60 (18): 1781-1784, for a hole at rest): psi = -psi_t t + G(r) with G' = 2 M psi_t/(r -
-- r-), r- = M - sqrt(M^2 - a^2) and psi_t = 2 sqrt(e_inf), so that u_theta = u_phi = 0 and 4 e =
-- -g^(mu nu) d_mu psi d_nu psi = psi_t^2 (1 + 2H) + 4 H psi_t G' - Delta G'^2/Sigma, with Sigma =
-- r^2 + a^2 cos^2(theta), H = M r/Sigma and Delta = r^2 - 2 M r + a^2; e_inf = 1 far from the hole.
-- The grid is logarithmic in r on [1.15, 10] and, in theta on [0, pi], finer at the equator than at
-- the poles, theta = pi (xi + sin(2 pi xi)/(4 pi)); the edges theta = 0 and pi are the axis; the
-- inner edge is inside the horizon, where every characteristic leaves (copy), and the outer edge
-- holds the exact state (fixed function); to t = 60.
-- The state is sqrt(gamma) [E, S_r, S_theta, S_phi], sqrt(gamma) = Sigma sin(theta) sqrt(1 + 2H),
-- momentum index down in the basis of the chart. Variant of
-- rt_dg_gr_ultra_rel_euler_kerr_accretion_tetrad_2x with the other Riemann solver.
-- At t = 60 the L1 difference between the cell averages and the cell averages of the exact solution,
-- over the L1 norm of the latter (weights dr dtheta), is 1.6e-3 (sqrt(gamma) E) and 3.4e-3
-- (sqrt(gamma) S_r), and 1.2e-3 and 2.9e-3 over the cells next to the axis alone. The exact flow has
-- no momentum along theta or phi: the largest cell average of sqrt(gamma) S_theta / r is 1.2e-3 of
-- the largest of sqrt(gamma) S_r, and sqrt(gamma) S_phi stays below 1e-13 of it.

local Vlasov = G0.Vlasov
local GRUltraRelEuler = G0.Vlasov.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
pi = math.pi -- Pi.
gas_gamma = 2.0 -- Adiabatic index (stiff gas, p = e).
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.9 -- Black-hole spin parameter a = J / M.
r_lo = 1.15 -- Lower edge (inside the horizon).
r_up = 10.0 -- Upper edge (inflow).
e_inf = 1.0 -- Rest-frame energy density far from the hole.
psi_t = 2.0 * math.sqrt(e_inf) -- Rate of the velocity potential, psi = -psi_t t + G(r).
r_inner = mass_bh - math.sqrt(mass_bh * mass_bh - spin_bh * spin_bh) -- Inner horizon r-.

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

local function evalInit(t, xn)
  local r = xn[1]
  local cos_th, sin_th = math.cos(xn[2]), math.sin(xn[2])

  -- Gradient of the velocity potential: d_t psi = -psi_t, d_r psi = G', with 4 e = -g^(mu nu) d_mu
  -- psi d_nu psi (g^tt = -(1 + 2H), g^tr = 2H, g^rr = Delta/Sigma).
  local sigma = r * r + spin_bh * spin_bh * cos_th * cos_th
  local two_h = 2.0 * mass_bh * r / sigma
  local delta = r * r - 2.0 * mass_bh * r + spin_bh * spin_bh
  local psi_r = 2.0 * mass_bh * psi_t / (r - r_inner)
  local four_e = psi_t * psi_t * (1.0 + two_h) + 2.0 * two_h * psi_t * psi_r - delta / sigma * psi_r * psi_r
  local e = 0.25 * four_e

  -- u_mu = d_mu psi/(2 sqrt(e)); the Lorentz factor of the Eulerian observer is alpha u^t with u^t =
  -- g^tt u_t + g^tr u_r and alpha = (1 + 2H)^(-1/2).
  local ur_cov = psi_r / math.sqrt(four_e)
  local lorentz = ((1.0 + two_h) * psi_t + two_h * psi_r) / math.sqrt(four_e * (1.0 + two_h))

  -- Conserved state sqrt(gamma) [E, S_r, S_theta, S_phi].
  local sqrt_det = sigma * sin_th * math.sqrt(1.0 + two_h)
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
    chart = "spheroidal",
    spheroidalParameter = spin_bh,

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
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh },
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
