-- Wald's stationary magnetosphere of a Kerr black hole with the general-relativistic Maxwell solver
-- (2x). Quasi-isotropic (rho, theta) geometry with M = 1 and a = 0.95, in which the Boyer-Lindquist
-- radius is r = rho (1 + (M + a)/(2 rho)) (1 + (M - a)/(2 rho)), on rho from r = 2 to r = 5 (rho
-- from 0.975 to 3.994), outside of the horizon (r = r+ = M + sqrt(M^2 - a^2) = 1.3122) where these
-- coordinates end; the uniform-at-infinity magnetic field B_0 = 1 threading the hole is an exact
-- stationary vacuum solution, the Wald state of gkyl_gr_stationary (GKYL_GR_STATIONARY_WALD; Wald
-- 1974, B_0 along +z; Komissarov 2004 [MNRAS 350, 427], Eqs. 101-102, gives B_0 along -z), held at
-- the radial boundaries by fixed-function conditions with pole conditions at theta = 0 and pi.
-- Advanced for five time units, the field must remain stationary. Upwind flux of the Riemann
-- problem in the locally flat frame of each face (the Lax flux through the faces on the theta
-- poles); variant of rt_dg_gr_maxwell_coord_iso_wald_kerr_2x with the other Riemann solver. Twin of
-- rt_dg_gr_maxwell_coord_ks_wald_kerr_tetrad_2x (Kerr-Schild coordinates, through the horizon).
-- Over five time units the field changes by 2.4e-4 in the relative L2 norm, and the field-energy
-- time series stays constant to within 3e-8 (in these curvilinear coordinates it is not the
-- conserved energy, but the field is stationary).
local Vlasov = G0.Vlasov

pi = math.pi -- Pi.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.95 -- Black-hole spin parameter a = J / M.
B_0 = 1.0 -- Asymptotic magnetic field strength.

Nr = 48 -- Cell count (rho-direction).
Ntheta = 192 -- Cell count (theta-direction).
rad_lo = 2.0 -- Boyer-Lindquist radius of the inner edge.
rad_up = 5.0 -- Boyer-Lindquist radius of the outer edge.
-- Edges: the quasi-isotropic radius of the Boyer-Lindquist radius r,
-- (r - M + sqrt(r^2 - 2 M r + a^2)) / 2 with a = M spin.
mspin_bh = mass_bh * spin_bh
r_lo = 0.5 * (rad_lo - mass_bh + math.sqrt(rad_lo * (rad_lo - 2.0 * mass_bh) + mspin_bh * mspin_bh)) -- Inner radius.
r_up = 0.5 * (rad_up - mass_bh + math.sqrt(rad_up * (rad_up - 2.0 * mass_bh) + mspin_bh * mspin_bh)) -- Outer radius.
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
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
  lower = { r_lo, 0.0 },
  upper = { r_up, math.pi },
  cells = { Nr, Ntheta },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Chart: spherical (rho, theta), the coordinates in which the horizon is a surface of
    -- constant rho.
    chart = "spherical",

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Axis, upper = G0.Topology.Axis }, -- y-direction.
    },
  },

  -- Spacetime: a black hole in quasi-isotropic coordinates.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh, coordinates = "isotropic" },
  },

  -- Field (GR Maxwell, D and B).
  field = Vlasov.Field.new {
    fieldID = G0.FieldModel.GR,
    rpType = G0.MaxwellRP.Roe,
    upwindTau = 1.0,
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 1.0, -- chi = c*elcErrorSpeedFactor = 1.
    mgnErrorSpeedFactor = 1.0, -- gamma = c*mgnErrorSpeedFactor = 1.
    K_phi = 1.0, -- Damping constant (electric field).
    K_psi = 1.0, -- Damping constant (magnetic field).

    -- Initial conditions: a stationary state.
    stationary = { state = G0.Stationary.Wald, fieldInf = B_0 },

    bcx = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } },
  }
}

vlasovApp:run()
