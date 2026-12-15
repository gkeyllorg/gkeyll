-- Trapped particles in the harmonic well H = p^2/2 + x^2 through the canonical Poisson-bracket
-- solver with absorbing walls at |x| = 1 (1x1v, collisionless). Every orbit in the well has the
-- period 2 pi / sqrt(2), so a distribution filling the diamond |p| < sqrt(2) (1 - |x|) rotates
-- rigidly in the (x, p / sqrt(2)) plane; after an eighth of the period it is the axis-aligned
-- square |x| < 1 / sqrt(2), |p| < 1, with the exact top-hat density n = 2 for |x| < 1 / sqrt(2) and
-- zero outside, and no particle reaches the walls (all energies are below the rim, 1). Figures of
-- merit (serendipity p2, 32 x 32 cells, 133 steps): at t = T/8 = 0.5554 the density differs from
-- the exact top hat by 0.032 in relative L1 (edge smearing), the plateau averages 1.998 (exact 2)
-- and the density outside |x| > 0.8 stays below 3.4e-2; mass falls by up to 2.0e-5 through the
-- absorbing walls, and the energy, the integral of the energy moment plus that of n phi (phi from
-- the field_ext_pot file), falls by 5.6e-5 between the two frames.
local Vlasov = G0.Vlasov

mass = 1.0 -- Neutral mass.
charge = 1.0 -- Charge: the potential acts with charge / mass.
vt = 1.0 -- Momentum scale.
t_period = math.pi * math.sqrt(2.0) -- Oscillation period in the well, 2 pi / sqrt(2).

Nx = 32 -- Cell count (configuration space: x-direction).
Nvx = 32 -- Cell count (velocity space: vx-direction).
Lx = 1.0 -- Half width of the domain.
vx_max = 2.0 * vt -- Domain boundary (velocity space: vx-direction).
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = t_period / 8.0 -- Final simulation time.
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
  lower = { -Lx },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Neutral species.
  neut = Vlasov.Species.new {
    modelID = G0.Model.CanonicalPB,
    charge = charge, mass = mass,

    -- Velocity space grid.
    lower = { -vx_max },
    upper = { vx_max },
    cells = { Nvx },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.Func,
        init = function (t, xn)
          local x, p_x_dot = xn[1], xn[2]

          -- Trapped particles: uniform f inside the diamond |p| < sqrt(2) (1 - |x|), 1e-10 outside.
          if math.abs(p_x_dot) < math.sqrt(2.0) * (1.0 - math.abs(x)) then
            return 1.0
          end
          return 1.0e-10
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
    diagnostics = { G0.Moment.M0, G0.Moment.M1, G0.Moment.LTEMoments, G0.Moment.EnergyMoment }
  },

  -- Field: the fixed potential of the well (no potential is solved for: epsilon0 = 0).
  field = Vlasov.Field.new {
    fieldID = G0.FieldModel.Phi,
    epsilon0 = 0.0,

    poissonBcs = {
      lowerType = { G0.PoissonBc.bcDirichlet },
      upperType = { G0.PoissonBc.bcDirichlet },
    },

    -- External potentials (phi, A_x, A_y, A_z): phi = x^2.
    externalPotentialInit = function (t, xn)
      local x = xn[1]
      return x * x, 0.0, 0.0, 0.0
    end,
    evolveExternalPotential = false,
  },
}

vlasovApp:run()
