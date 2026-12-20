-- Transonic spherical accretion onto a Schwarzschild black hole of mass M = 1 for the general
-- relativistic Euler equations of an ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma =
-- 4/3, with the DG solver (2x, polynomial order 1, positivity limiter, geometric source inside each
-- stage) and the Lax flux with the largest speed in the curved coordinates, in the spherical chart
-- (rho, theta) of isotropic coordinates (the areal radius is r = rho psi^2 with psi = 1 + M/(2
-- rho): alpha = (1 - M/(2 rho))/psi, no shift, gamma_ij = psi^4 times the flat metric, sqrt(gamma)
-- = psi^6 rho^2 sin(theta)). With n = e^(1/gas_gamma), stationary spherical flow conserves r^2 n
-- u^r = -Ndot and n^(gas_gamma - 1) u_t = -B, with u_t^2 = 1 - 2M/r + (u^r)^2 (the flow of F. C.
-- Michel (1972), "Accretion of matter by condensed objects", Astrophysics and Space Science 15 (1):
-- 153-160, for this gas). The sound speed is sqrt(gas_gamma - 1), so the sonic point, where (u^r)^2
-- = M/(2r) = (gas_gamma - 1)/(3 gas_gamma - 2), is at r = 3M for every accretion rate; e = 1 there,
-- and the flow is subsonic outside it and supersonic inside: the state at r is the root n of
-- (B/n^(gas_gamma - 1))^2 - Ndot^2/(n^2 r^4) - (1 - 2M/r) above the sonic value of that radius for
-- r > 3M and below it for r < 3M (bisection). It is the Michel state of gkyl_gr_stationary
-- (GKYL_GR_STATIONARY_MICHEL). The grid is logarithmic in rho from r = 2.5 to r = 10 (rho from
-- 1.309 to 8.972) and, in theta on [0, pi], finer at the equator than at the poles, theta = pi (xi
-- + sin(2 pi xi)/(4 pi)); the edges theta = 0 and pi are the axis; the flow is supersonic at the
-- inner edge, outside of the horizon (r = 2) where these coordinates end, and every characteristic
-- leaves there (copy), and the outer edge holds the exact state (fixed function); to t = 60. The
-- state is sqrt(gamma) [E, S_rho, S_theta, S_phi], momentum index down in the basis of the chart.
-- Variant of rt_dg_gr_ultra_rel_euler_coord_iso_sph_michel_tetrad_2x with the other Riemann solver.
-- Twin of rt_dg_gr_ultra_rel_euler_coord_ks_sph_michel_2x (Kerr-Schild coordinates, through the
-- horizon). At t = 60 the L1 difference between the cell averages and those of the initial
-- projection of the exact state, over the L1 norm of the latter (sums over the cells), is 1.9e-4
-- (sqrt(gamma) E) and 5.3e-5 (sqrt(gamma) S_rho). The largest cell average of sqrt(gamma) S_theta /
-- rho is below 2e-15 of the largest of sqrt(gamma) S_rho.

local Vlasov = G0.Vlasov
local GRUltraRelEuler = G0.Vlasov.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
pi = math.pi -- Pi.
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
rad_lo = 2.5 -- Areal radius of the lower edge.
rad_up = 10.0 -- Areal radius of the upper edge.
-- Edges: the isotropic radius of the areal radius r, (r - M + sqrt(r (r - 2 M))) / 2.
r_lo = 0.5 * (rad_lo - mass_bh + math.sqrt(rad_lo * (rad_lo - 2.0 * mass_bh))) -- Lower edge.
r_up = 0.5 * (rad_up - mass_bh + math.sqrt(rad_up * (rad_up - 2.0 * mass_bh))) -- Upper edge (inflow).
e_sonic = 1.0 -- Rest-frame energy density at the sonic radius.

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

  -- Spacetime: a black hole in isotropic coordinates.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0, coordinates = "isotropic" },
  },

  -- Fluid.
  gr_ultra_rel_euler = Vlasov.FluidSpecies.new {
    equation = gr_ultra_rel_euler,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.Michel,
      refDensity = e_sonic,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (rho-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
