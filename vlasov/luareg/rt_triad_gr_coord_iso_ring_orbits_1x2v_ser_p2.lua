-- Ring of bound orbits around a Schwarzschild black hole in isotropic coordinates (the rho and phi
-- directions of the spherical chart, in the equatorial plane; the areal radius is r = rho psi^2
-- with psi = 1 + M/(2 rho)), whose observers are at rest, so that the radial momenta of the orbits
-- are symmetric about zero, through the GR triad Vlasov solver (1x2v, collisionless). f = sqrt(h)
-- n0 exp(-(E - E_c(L))/T) exp(-(L - L_c)^2 / 2 sigma_L^2), with sqrt(h) the metric determinant that
-- the triad distribution carries as a density in the tetrad momenta, E = -p_t and L = p_phi the
-- integrals of motion, E_c(L) the energy of the circular orbit with angular momentum L and L_c that
-- of the circular orbit at r = 10 M, T = 1e-3 (the epicyclic frequency there is 0.63 of the orbital
-- one, so this energy spread already makes the ring two M wide) and sigma_L = 0.1, is an exact
-- stationary state (the ring-orbits state of gkyl_gr_stationary, GKYL_GR_STATIONARY_RING_ORBITS),
-- the relativistic analogue of the Newtonian ring test; its density profile must be unchanged after
-- t = 50 M, a quarter of the orbital period, with absorbing walls at the areal radii r = 5 M and 15
-- M (rho = 3.936 M and 13.983 M), beyond the pericentres and apocentres of the ring's eccentric
-- edge orbits. Twin of rt_triad_gr_coord_ks_ring_orbits_1x2v (Kerr-Schild coordinates). Figures of
-- merit (serendipity p2, 25 x 16 x 36 cells, 507 steps): at t = 50 M the density n = M0 / sqrt(h),
-- sqrt(h) = psi^4 rho, differs from its initial projection by 7.0e-3 in relative L1 (int |n - n_0|
-- drho / int n_0 drho) and by at most 1.6e-2 of the peak density (pointwise); mass and kinetic
-- energy change by -7.7e-3 and -5.7e-3 as the eccentric edge orbits reach the absorbing walls.
local Vlasov = G0.Vlasov

mass = 1.0 -- Neutral mass.
charge = 0.0 -- Neutral charge.
mass_bh = 1.0 -- Black hole mass M.
spin_bh = 0.0 -- Black hole spin a = J/M.
n0 = 1.0 -- Amplitude of the distribution function.
r_c = 10.0 -- Radius of the central circular orbit.
T0 = 1.0e-3 -- Energy spread of the ring about the circular-orbit energy.
sigma_L = 0.1 -- Width of the Gaussian angular-momentum window.

Nr = 25 -- Cell count (configuration space: radial direction).
Nvr = 16 -- Cell count (velocity space: radial momentum).
Nvphi = 36 -- Cell count (velocity space: azimuthal momentum).
rad_min = 5.0 -- Areal radius of the inner edge.
rad_max = 15.0 -- Areal radius of the outer edge.
-- Edges: the isotropic radius of the areal radius r, (r - M + sqrt(r (r - 2 M))) / 2.
r_min = 0.5 * (rad_min - mass_bh + math.sqrt(rad_min * (rad_min - 2.0 * mass_bh))) -- Inner radius (absorbing).
r_max = 0.5 * (rad_max - mass_bh + math.sqrt(rad_max * (rad_max - 2.0 * mass_bh))) -- Outer radius (absorbing).
pr_lo = -0.25 -- Lower boundary of the radial momentum domain (orbits have |p_r| below 0.05).
pr_hi = 0.25 -- Upper boundary of the radial momentum domain.
pphi_lo = 0.23 -- Lower boundary of the azimuthal momentum domain (L / r spans 0.27 to 0.7).
pphi_hi = 0.72 -- Upper boundary of the azimuthal momentum domain.
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 50.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { r_min },
  upper = { r_max },
  cells = { Nr },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    chart = "spherical",
    coordinates = { "r", "phi" },

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Spacetime: a black hole in isotropic coordinates.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh / mass_bh, coordinates = "isotropic" },
  },

  -- Neutral species.
  neut = Vlasov.Species.new {
    modelID = G0.Model.TriadGR,
    charge = charge, mass = mass,

    -- Velocity space grid.
    lower = { pr_lo, pphi_lo },
    upper = { pr_hi, pphi_hi },
    cells = { Nvr, Nvphi },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.GRStationary,
        stationary = {
          state = G0.Stationary.RingOrbits,
          ringDensity = n0,
          ringRadius = r_c,
          ringTemperature = T0,
          ringWidth = sigma_L,
        },
      }
    },

    bcx = {
      lower = {
        type = G0.SpeciesBc.bcAbsorb
      },
      upper = {
        type = G0.SpeciesBc.bcAbsorb
      }
    },

    evolve = true, -- Evolve species?
    diagnostics = { G0.Moment.M0, G0.Moment.M1 }
  },

  skipField = true,
}

vlasovApp:run()
