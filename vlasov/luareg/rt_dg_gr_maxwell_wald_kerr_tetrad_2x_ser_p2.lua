-- Wald's stationary magnetosphere of a Kerr black hole with the general-relativistic Maxwell solver
-- (2x). Kerr-Schild (r, theta) geometry with M = 1 and a = 0.95; the uniform-at-infinity magnetic
-- field B_0 = 1 threading the hole is an exact stationary vacuum solution
-- (Wald 1974, B_0 along +z; Komissarov 2004 [MNRAS 350, 427], Eqs. 101-102, gives B_0 along -z),
-- held at the radial boundaries by fixed-function conditions with pole conditions at theta = 0 and
-- pi. Advanced for five time units, the field must remain stationary. Upwind flux of the Riemann
-- problem in the locally flat frame of each face (the Lax flux through the faces on the theta
-- poles); variant of rt_dg_gr_maxwell_wald_kerr_2x with the other Riemann solver. Over five time
-- units the field changes by 1.8e-4 in the relative L2 norm, and the field-energy time series stays
-- constant to 6.5e-7 (in these curvilinear coordinates it is not the conserved energy, but the
-- field is stationary).
local Vlasov = G0.Vlasov

pi = math.pi -- Pi.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.95 -- Black-hole spin parameter a = J / M (Kerr-Schild coordinates).
B_0 = 1.0 -- Asymptotic magnetic field strength.

Nr = 48 -- Cell count (r-direction).
Ntheta = 192 -- Cell count (theta-direction).
r_lo = 0.9 -- Inner radius.
r_up = 5.0 -- Outer radius.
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
    -- Chart: spheroidal (r, theta), the coordinates in which the horizon is a surface of
    -- constant r.
    chart = "spheroidal",
    spheroidalParameter = spin_bh,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Axis, upper = G0.Topology.Axis }, -- y-direction.
    },
  },

  -- Spacetime: a Kerr-Schild black hole.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh },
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

    -- Initial conditions function (D^i, B^i, phi, psi).
    init = function (t, xn)
      local r, theta = xn[1], xn[2]
      local M = mass_bh
      local a = spin_bh

      -- Wald's stationary magnetosphere of a Kerr black hole in Kerr-Schild coordinates
      -- (Wald 1974, B_0 along +z; Komissarov 2004 [MNRAS 350, 427], Eqs. 101-102, gives B_0
      -- along -z): contravariant D^i and B^i.
      local ct, st = math.cos(theta), math.sin(theta)
      local ct2, st2 = ct * ct, st * st
      local a2 = a * a
      local a4, a6 = a2 * a2, a2 * a2 * a2
      local r2 = r * r
      local r3, r4, r5, r6 = r2 * r, r2 * r2, r2 * r2 * r, r2 * r2 * r2
      local rho_sq = r2 + a2 * ct2
      local rho = math.sqrt(rho_sq)
      local sqrt_fac = math.sqrt(1.0 + 2.0 * M * r / rho_sq)
      local denom_root = math.sqrt(2.0 * M * r + rho_sq)
      local poly = r5 + 2.0 * a2 * r3 * ct2 + 2.0 * M * a2 * r2 - M * a4 * ct2 - M * a4 * ct2 * ct2
        + a4 * r * ct2 * ct2 - M * a2 * r2 * st2

      local Dr = (B_0 * M * a * sqrt_fac * (st2 - 2.0) * (a2 * st2 - a2 + r2)
          * (a4 - a4 * st2 + r4 + 2.0 * a2 * r2 - a2 * r2 * st2 + 2.0 * M * a2 * r * st2))
          / ((rho_sq * rho_sq * rho_sq) * (2.0 * M * r + rho_sq))
        + (2.0 * B_0 * M * a * r * st2 * sqrt_fac * poly)
          / ((rho_sq * rho_sq * rho_sq) * (2.0 * M * r + rho_sq))
      local Dtheta = (2.0 * B_0 * M * a * a * a * r * ct * st * sqrt_fac * (ct2 + 1.0))
        / ((rho_sq * rho_sq) * (2.0 * M * r + rho_sq))
      local Dphi = (B_0 * M * a2 * sqrt_fac * (st2 - 2.0) * (a2 * st2 - a2 + r2)) / (rho_sq * rho_sq * rho_sq)
        + (2.0 * B_0 * M * r * sqrt_fac * poly)
          / ((rho_sq * rho_sq) * (a2 - a2 * st2 + r2) * (2.0 * M * r + rho_sq))
      local Br = (B_0 * ct
          * (a6 * ct2 * ct2 + r6 + a2 * r4 + 2.0 * a2 * r4 * ct2 + 2.0 * a4 * r2 * ct2
            + a4 * r2 * ct2 * ct2 - 2.0 * M * a4 * r - 2.0 * M * a4 * r * ct2 * ct2 - 4.0 * M * a2 * r3 * ct2))
        / ((rho_sq * rho_sq * rho) * denom_root)
      local Btheta = -(B_0 * st * poly) / ((rho_sq * rho_sq * rho) * denom_root)
      local Bphi = (B_0 * a * ct * (a4 * ct2 * ct2 + 2.0 * M * r3 + r4 + 2.0 * a2 * r2 * ct2 - 2.0 * M * a2 * r))
        / ((rho_sq * rho_sq * rho) * denom_root)

      return Dr, Dtheta, Dphi, Br, Btheta, Bphi, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } },
  }
}

vlasovApp:run()
