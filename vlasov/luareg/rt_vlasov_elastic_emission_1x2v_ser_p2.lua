-- Elastic backscattering of electrons from a wall (Vlasov, 1x2v, no field). A uniform Maxwellian
-- (density 1, temperature 1, at rest) streams freely between a specular wall at x = 0 and an
-- emitting wall at x = Lx that reflects each electron specularly with the energy-dependent
-- probability of Cazaux (2012, doi:10.1063/1.3691956), Y = ((1 - sqrt G)/(1 + sqrt G))^2 with
-- G = 1 + (E_F + phi)/E, E = m v^2/2, E_F = 7 and phi = 4.5 (in units of the temperature). Both
-- reflections conserve the energy, so an electron of speed |v_x| hits the emitting wall m or m + 1
-- times by t, m = floor(|v_x| t/(2 Lx)), and the surviving fraction is
--   N(t)/N(0) = int f0 [(1 - r) Y^m + r Y^(m + 1)] d^2v / int f0 d^2v, r = |v_x| t/(2 Lx) - m.
-- At t_end = 3 the integrated M0 gives N/N(0) = 0.4615, against 0.4622 from the formula evaluated
-- by Gauss-Legendre quadrature over the velocity box, and it stays within 1.2e-3 of the formula
-- over the run. The emitted distribution (elc_bc_up_<frame>.gkyl) is written at every frame.
local Vlasov = G0.Vlasov

-- Physical constants (using normalized code units).
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.

n0 = 1.0 -- Reference number density.
T0 = 1.0 -- Reference temperature.

-- Elastic backscattering (Cazaux), energies in units of the temperature.
E_F = 7.0 -- Fermi energy of the wall.
phi = 4.5 -- Work function of the wall.

-- Derived physical quantities (using normalized code units).
vt = math.sqrt(T0 / mass_elc) -- Thermal velocity.

-- Simulation parameters.
Nx = 16 -- Cell count (configuration space: x-direction).
Nvx = 16 -- Cell count (velocity space: vx-direction).
Nvy = 16 -- Cell count (velocity space: vy-direction).
Lx = 1.0 -- Domain size (configuration space: x-direction).
vx_max = 6.0 * vt -- Domain boundary (velocity space: vx-direction).
vy_max = 6.0 * vt -- Domain boundary (velocity space: vy-direction).
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 3.0 -- Final simulation time.
num_frames = 3 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Elastic backscattering at the wall, with no inelastic (secondary) emission. The model takes
-- the unit charge that converts m v^2 / 2 to the energy unit of E_F and phi; with energies in
-- units of the temperature and T0 = 1 in code units, that charge is 1.
emission = G0.Vlasov.Emission.new {
  elastic = G0.Vlasov.EmissionElastic.Cazaux.new { charge = 1.0, EF = E_F, phi = phi },
}

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Electrons.
  elc = Vlasov.Species.new {
    modelID = G0.Model.Default,
    charge = charge_elc, mass = mass_elc,

    -- Velocity space grid.
    lower = { -vx_max, -vy_max },
    upper = { vx_max, vy_max },
    cells = { Nvx, Nvy },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.LTE,

        densityInit = function (t, xn)
          return n0 -- Number density.
        end,
        temperatureInit = function (t, xn)
          return T0 -- Isotropic temperature.
        end,
        driftVelocityInit = function (t, xn)
          return 0.0, 0.0 -- Drift velocity.
        end,

        correctAllMoments = true
      }
    },

    bcx = {
      lower = {
        type = G0.SpeciesBc.bcReflect
      },
      upper = {
        type = G0.SpeciesBc.bcEmission,
        emission = emission
      }
    },

    evolve = true, -- Evolve species?
    diagnostics = { G0.Moment.M0, G0.Moment.M1, G0.Moment.M2 }
  },

  skipField = true,
}

vlasovApp:run()
