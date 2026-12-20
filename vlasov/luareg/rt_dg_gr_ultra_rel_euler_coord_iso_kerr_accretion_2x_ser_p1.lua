-- Stationary accretion of a stiff gas, p = e (gas_gamma = 2, sound speed 1), onto a Kerr black hole
-- of mass M = 1 and spin a = 0.9 at rest in the gas, for the general relativistic Euler equations
-- of an ultra-relativistic gas, p = (gas_gamma - 1) e, with the DG solver (2x, polynomial order 1,
-- positivity limiter, geometric source inside each stage) and the Lax flux with the largest speed
-- in the curved coordinates, in the spherical chart (rho, theta): quasi-isotropic coordinates, in
-- which the Boyer-Lindquist radius is r = rho (1 + (M + a)/(2 rho)) (1 + (M - a)/(2 rho)) and which
-- end at the horizon r = r+ = M + sqrt(M^2 - a^2) = 1.4359 (rho = sqrt(M^2 - a^2)/2), with phi the
-- coordinate of the symmetry. Irrotational flow of this gas has a velocity potential, 2 sqrt(e)
-- u_mu = d_mu psi, which obeys the wave equation, and the stationary solution regular at the
-- horizon is exact (C. Petrich, S. Shapiro and S. Teukolsky (1988), "Accretion onto a moving black
-- hole: an exact solution", Physical Review Letters 60 (18): 1781-1784, for a hole at rest): psi =
-- -psi_t t + G(r), t the time of Kerr-Schild coordinates, with G' = 2 M psi_t/(r - r-), r- = M -
-- sqrt(M^2 - a^2) and psi_t = 2 sqrt(e_inf), so that u_theta = u_phi = 0 and 4 e = -g^(mu nu) d_mu
-- psi d_nu psi = psi_t^2 (1 + 2H) + 4 H psi_t G' - Delta G'^2/Sigma, with Sigma = r^2 + a^2
-- cos^2(theta), H = M r/Sigma and Delta = r^2 - 2 M r + a^2; e_inf = 1 far from the hole. It is the
-- state of gkyl_gr_stationary for this flow (GKYL_GR_STATIONARY_PETRICH_SHAPIRO_TEUKOLSKY). The
-- grid is logarithmic in rho from r = 2 to r = 10 (rho from 0.950 to 8.995), outside of the
-- horizon, and, in theta on [0, pi], finer at the equator than at the poles, theta = pi (xi + sin(2
-- pi xi)/(4 pi)); the edges theta = 0 and pi are the axis; both edges of the radial direction hold
-- the exact state (fixed function): the sound speed of this gas is that of light, so outside of the
-- horizon a characteristic enters through the inner edge; to t = 60. The state is sqrt(gamma) [E,
-- S_rho, S_theta, S_phi], sqrt(gamma) = sin(theta) sqrt(Sigma A)/rho with A = (r^2 + a^2)^2 - Delta
-- a^2 sin^2(theta), momentum index down in the basis of the chart. Variant of
-- rt_dg_gr_ultra_rel_euler_coord_iso_kerr_accretion_tetrad_2x with the other Riemann solver. Twin
-- of rt_dg_gr_ultra_rel_euler_coord_ks_kerr_accretion_2x (Kerr-Schild coordinates, through the
-- horizon). At
-- t = 60 the L1 difference between the cell averages and those of the initial projection of the
-- exact state, over the L1 norm of the latter (sums over the cells), is 6.0e-4 (sqrt(gamma) E) and
-- 4.5e-3 (sqrt(gamma) S_rho). The exact flow has no momentum along theta or phi: the largest cell
-- average of sqrt(gamma) S_theta / rho is 7.6e-5 of the largest of sqrt(gamma) S_rho, and that of
-- sqrt(gamma) S_phi is below 6e-17 of it (below 3e-16 at t = 0).

local Vlasov = G0.Vlasov
local GRUltraRelEuler = G0.Vlasov.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
pi = math.pi -- Pi.
gas_gamma = 2.0 -- Adiabatic index (stiff gas, p = e).
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.9 -- Black-hole spin parameter a = J / M.
rad_lo = 2.0 -- Boyer-Lindquist radius of the lower edge.
rad_up = 10.0 -- Boyer-Lindquist radius of the upper edge.
-- Edges: the quasi-isotropic radius of the Boyer-Lindquist radius r,
-- (r - M + sqrt(r^2 - 2 M r + a^2)) / 2 with a = M spin.
mspin_bh = mass_bh * spin_bh
r_lo = 0.5 * (rad_lo - mass_bh + math.sqrt(rad_lo * (rad_lo - 2.0 * mass_bh) + mspin_bh * mspin_bh)) -- Lower edge.
r_up = 0.5 * (rad_up - mass_bh + math.sqrt(rad_up * (rad_up - 2.0 * mass_bh) + mspin_bh * mspin_bh)) -- Upper edge (inflow).
e_inf = 1.0 -- Rest-frame energy density far from the hole.

-- Simulation parameters.
Nr = 32 -- Cell count (rho-direction).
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
    -- rho = r_lo (r_up/r_lo)^xi and the polar angle theta = pi (eta + sin(2 pi eta)/(4 pi)), finer at
    -- the equator than at the poles.
    mapc2pPos = {
      { pmap = function (t, xc) return r_lo * (r_up / r_lo) ^ xc[1] end },
      { pmap = function (t, xc) return pi * (xc[1] + 0.5 * math.sin(2.0 * pi * xc[1]) / (2.0 * pi)) end },
    },

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- rho-direction.
      { lower = G0.Topology.Axis, upper = G0.Topology.Axis }, -- theta-direction.
    },
  },

  -- Spacetime: a black hole in quasi-isotropic coordinates.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh, coordinates = "isotropic" },
  },

  -- Fluid.
  gr_ultra_rel_euler = Vlasov.FluidSpecies.new {
    equation = gr_ultra_rel_euler,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.PetrichShapiroTeukolsky,
      energyInf = e_inf,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (rho-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
