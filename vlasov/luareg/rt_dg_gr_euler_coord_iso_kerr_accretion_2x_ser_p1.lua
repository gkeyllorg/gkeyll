-- Accretion onto a Kerr black hole of mass M = 1 and spin a = 0.9 for the general relativistic
-- Euler equations of a Synge gas with three velocity dimensions, with the DG solver (2x, polynomial
-- order 1, positivity limiter, geometric source inside each stage) and the Lax flux with the
-- largest speed in the curved coordinates, in the spherical chart (rho, theta): quasi-isotropic
-- coordinates, in which the Boyer-Lindquist radius is r = rho (1 + (M + a)/(2 rho))
-- (1 + (M - a)/(2 rho)) and which end at the horizon r = r+ = M + sqrt(M^2 - a^2) = 1.4359
-- (rho = sqrt(M^2 - a^2)/2), with phi the coordinate of the symmetry. The grid is logarithmic in
-- rho from r = 2 to r = 10 (rho from 0.950 to 8.995), outside of the horizon (the flow is
-- supersonic at the inner edge, where every characteristic leaves: copy) and, in theta on [0, pi],
-- finer at the equator than at the poles, theta = pi (xi + sin(2 pi xi)/(4 pi)); the edges
-- theta = 0 and pi are the axis. The initial state, held at the outer edge (fixed function), is the
-- Michel state of gkyl_gr_stationary with michel_relax_spin (GKYL_GR_STATIONARY_MICHEL): the gas of
-- Michel's transonic accretion flow onto the hole without spin of the same mass (sonic radius 20,
-- rest-mass density 1 there), with its density, pressure and energy h u_t = -B at the
-- Boyer-Lindquist radius r, falling in with u_phi = u_theta = 0. It is not a solution of the Kerr
-- spacetime, and the flow relaxes to a steady one by t = 100. The inflow is supersonic at the outer
-- edge, so the steady rest-mass flux is that of the held state through that edge: the rest-mass
-- density times int sqrt(R) sin(theta) dtheta, 126.55 per unit phi at r = 10, with
-- R = (r^2 + a^2)^2 E^2 - Delta (Sigma + a^2 sin^2(theta) E^2) and E = B/h. The state is
-- sqrt(gamma) [D, S_rho, S_theta, S_phi, tau], momentum index down in the basis of the chart.
-- Variant of rt_dg_gr_euler_coord_iso_kerr_accretion_tetrad_2x with the other Riemann solver. Twin
-- of rt_dg_gr_euler_coord_ks_kerr_accretion_2x (Kerr-Schild coordinates, through the horizon),
-- which starts from the same gas and must reach the same flux. At t = 100 the rest-mass flux
-- through the cells of each radius, the sum over theta of alpha v^rho sqrt(gamma) D dtheta of the
-- cell averages (these coordinates have no radial shift), is -126.56 on average, with
-- (max - min)/|mean| over the radii 5.0e-4; sqrt(gamma) S_phi, zero to round-off at t = 0
-- (below 2e-12) and conserved, is below 5e-14 at t = 100.

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
pi = math.pi -- Pi.
vdim = 3 -- Velocity dimensions of the gas (Synge equation of state).
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.9 -- Black-hole spin parameter a = J / M.
rad_lo = 2.0 -- Boyer-Lindquist radius of the lower edge.
rad_up = 10.0 -- Boyer-Lindquist radius of the upper edge.
-- Edges: the quasi-isotropic radius of the Boyer-Lindquist radius r,
-- (r - M + sqrt(r^2 - 2 M r + a^2)) / 2 with a = M spin.
mspin_bh = mass_bh * spin_bh
r_lo = 0.5 * (rad_lo - mass_bh + math.sqrt(rad_lo * (rad_lo - 2.0 * mass_bh) + mspin_bh * mspin_bh)) -- Lower edge.
r_up = 0.5 * (rad_up - mass_bh + math.sqrt(rad_up * (rad_up - 2.0 * mass_bh) + mspin_bh * mspin_bh)) -- Upper edge (inflow).
r_sonic = 20.0 -- Sonic radius.
rho_sonic = 1.0 -- Rest-mass density at the sonic radius.

-- Simulation parameters.
Nr = 32 -- Cell count (r-direction).
Ntheta = 16 -- Cell count (theta-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 100.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
gr_euler = GREuler.new { eos = G0.SrEulerEOS.Synge, vdim = vdim, rpType = "lax" }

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
  gr_euler = Vlasov.FluidSpecies.new {
    equation = gr_euler,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.Michel,
      refDensity = rho_sonic,
      sonicRadius = r_sonic,
      relaxSpin = true,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (r-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
