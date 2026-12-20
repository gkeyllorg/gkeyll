-- Circular geodesic of a phase-space blob around a Kerr black hole with spin a = 0.8 M (prograde
-- orbit) in quasi-isotropic coordinates (the rho and phi directions of the spherical chart, in the
-- equatorial plane; the Boyer-Lindquist radius is r = rho (1 + (M + a)/(2 rho)) (1 + (M - a)/(2
-- rho))) through the GR triad Vlasov solver (2x2v, collisionless). The blob starts at r0 = 8 M with
-- the tetrad momenta of the prograde circular orbit (Boyer-Lindquist E and L; the observers of
-- these coordinates see no radial momentum, and the azimuthal one is L / sqrt(g_phiphi)) at the
-- centre of the momentum grid, so its density centroid must stay at the radius rho0 = 6.9871 of r0
-- and advance in phi at the orbital frequency Omega = sqrt(M) / (r0^(3/2) + a sqrt(M)) over t = 25
-- M; the Kerr and Schwarzschild frequencies differ by 3.5 percent. Twin of
-- rt_triad_gr_coord_ks_geodesic_kerr_2x2v (Kerr-Schild coordinates). Figures of merit (serendipity
-- p2, 12 x 24 x 6 x 6 cells, 118 steps): at t = 25 M the number-weighted density centroid (int x M0
-- drho dphi / int M0 drho dphi, cells 0.334 in rho and 0.262 in phi) is at (rho, phi) = (6.9876,
-- 4.2101) against the exact (6.9871, 4.2087) after Omega t = 1.067 rad, i.e. within 0.002 cells in
-- rho and 0.006 cells in phi; the integrated M0 changes by 9.2e-4 through the absorbing walls.
local Vlasov = G0.Vlasov

mass = 1.0 -- Neutral mass.
charge = 0.0 -- Neutral charge.
mass_bh = 1.0 -- Black hole mass M.
spin_bh = 0.8 -- Black hole spin a = J/M.
r0 = 8.0 -- Orbit radius (Boyer-Lindquist).
-- Quasi-isotropic radius of the Boyer-Lindquist radius r: (r - M + sqrt(r^2 - 2 M r + a^2)) / 2.
rho0 = 0.5 * (r0 - mass_bh + math.sqrt(r0 * (r0 - 2.0 * mass_bh) + spin_bh * spin_bh))
phi0 = math.pi -- Initial azimuth of the blob.

v_c = math.sqrt(mass_bh / r0) -- Orbital velocity parameter sqrt(M / r0).
-- Specific energy of the prograde circular orbit (Boyer-Lindquist).
E_c = (1.0 - (2.0 * v_c * v_c) + (spin_bh * v_c * v_c * v_c)) /
  math.sqrt(1.0 - (3.0 * v_c * v_c) + (2.0 * spin_bh * v_c * v_c * v_c))
-- Specific angular momentum of the circular orbit.
L_c = math.sqrt(mass_bh * r0) *
  (1.0 - (2.0 * spin_bh * v_c * v_c * v_c) + (spin_bh * spin_bh * v_c * v_c * v_c * v_c)) /
  math.sqrt(1.0 - (3.0 * v_c * v_c) + (2.0 * spin_bh * v_c * v_c * v_c))
-- Metric component g_phiphi at r0 (equator).
g_pp = (r0 * r0) + (spin_bh * spin_bh) + (2.0 * mass_bh * spin_bh * spin_bh / r0)
pr0 = 0.0 -- Tetrad momentum p_r of the orbit: none for these observers.
pphi0 = L_c / math.sqrt(g_pp) -- Tetrad momentum p_phi of the orbit.
-- Orbital angular frequency dphi/dt of the circular orbit.
omega_orb = math.sqrt(mass_bh) / ((r0 * math.sqrt(r0)) + (spin_bh * math.sqrt(mass_bh)))

Nr = 12 -- Cell count (configuration space: radial direction).
Nphi = 24 -- Cell count (configuration space: azimuthal direction).
Nvr = 6 -- Cell count (velocity space: radial momentum).
Nvphi = 6 -- Cell count (velocity space: azimuthal momentum).
rad_min = 6.0 -- Boyer-Lindquist radius of the inner edge.
rad_max = 10.0 -- Boyer-Lindquist radius of the outer edge.
r_min = 0.5 * (rad_min - mass_bh + math.sqrt(rad_min * (rad_min - 2.0 * mass_bh) + spin_bh * spin_bh)) -- Inner radius of the domain.
r_max = 0.5 * (rad_max - mass_bh + math.sqrt(rad_max * (rad_max - 2.0 * mass_bh) + spin_bh * spin_bh)) -- Outer radius of the domain.
pr_lo = pr0 - 0.2 -- Lower boundary of the radial momentum domain.
pr_hi = pr0 + 0.2 -- Upper boundary of the radial momentum domain.
pphi_lo = pphi0 - 0.15 -- Lower boundary of the azimuthal momentum domain.
pphi_hi = pphi0 + 0.15 -- Upper boundary of the azimuthal momentum domain.
sigma_r = (r_max - r_min) / (2.0 * Nr) -- Blob width in r (half a cell).
sigma_phi = 2.0 * math.pi / (2.0 * Nphi) -- Blob width in phi (half a cell).
sigma_pr = (pr_hi - pr_lo) / (4.0 * Nvr) -- Blob width in p_r (a quarter cell).
sigma_pphi = (pphi_hi - pphi_lo) / (4.0 * Nvphi) -- Blob width in p_phi (a quarter cell).
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 25.0 -- Final simulation time.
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
  lower = { r_min, 0.0 },
  upper = { r_max, 2.0 * math.pi },
  cells = { Nr, Nphi },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    chart = "spherical",
    coordinates = { "r", "phi" },

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Spacetime: a black hole in quasi-isotropic coordinates.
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
        projectionID = G0.Projection.Func,
        init = function (t, xn)
          local r, phi, p_r, p_phi = xn[1], xn[2], xn[3], xn[4]

          -- Gaussian blob in phase space centred on the circular orbit (rho0, phi0, pr0, pphi0).
          local dr, dphi = (r - rho0) / sigma_r, (phi - phi0) / sigma_phi
          local dpr, dpphi = (p_r - pr0) / sigma_pr, (p_phi - pphi0) / sigma_pphi
          return math.exp(-0.5 * ((dr * dr) + (dphi * dphi) + (dpr * dpr) + (dpphi * dpphi)))
        end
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
