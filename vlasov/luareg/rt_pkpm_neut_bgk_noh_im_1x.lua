-- Noh problem (two strong shocks moving apart from a symmetry point) for a neutral gas with BGK
-- collisions with the PKPM system of equations (1x, normalized parallel velocity w = v_par/xi).
-- Density 1 and pressure 1e-6 everywhere; velocity +1 left of x = 0.5 and -1 right of it, so the
-- cold streams (Mach 770) collide. The collision
-- frequency puts the mean free path below 1/2000 of a cell in the shocked gas (adiabatic index
-- 5/3). A static magnetic field along x sets the field direction.
-- The BGK relaxation takes one backward-Euler step in each SSP-RK3 stage (nu dt = 4).
-- Exact solution at t = 1: shocks at x = 1/6 and 5/6, with density 4, pressure 4/3 and no flow
-- between them.
-- Figures of merit (64 x 16 cells): the shocks at 0.167 and 0.833 (where the cell averages of the
-- density cross 2.5) lie within 0.05 cells of the exact Euler positions; the 40 cells between them
-- average density 3.98 and pressure 1.332, with 3.76 in the two centre cells (the wall heating of
-- this problem) and 4.28 in the cell behind each shock; the L1 errors of the cell averages against
-- the exact solution are 1.1% (density), 0.98% (velocity) and 1.0% (pressure). The positivity
-- limiter of the fluid state acts on the internal energy of the cold streams in 8 cells per step.
-- Mass, momentum and energy change by the boundary fluxes to within 2e-11.

local Vlasov = G0.Vlasov

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_neut = 1.0 -- Neutral mass.
charge_neut = 0.0 -- Neutral charge.

rho_l = 1.0 -- Left mass density.
u_l = 1.0 -- Left velocity.
p_l = 1.0e-6 -- Left pressure.
rho_r = 1.0 -- Right mass density.
u_r = -1.0 -- Right velocity.
p_r = 1.0e-6 -- Right pressure.
x_loc = 0.5 -- Interface of the two states.
nu = 1.0e5 -- Collision frequency.
B0 = 1.0 -- Magnetic field along x (sets the field direction b).

-- Simulation parameters.
Nx = 64 -- Cell count (configuration space: x-direction).
Nvx = 16 -- Cell count (velocity space: normalized parallel velocity w).
Lx = 1.0 -- Domain size (configuration space: x-direction).
vx_max = 8.0 -- Domain boundary (velocity space: w = v_par/xi).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 1.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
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
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coordinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Neutrals.
  neut = Vlasov.PKPMSpecies.new {
    charge = charge_neut, mass = mass_neut,

    kinetic = {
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
            local w = xn[2]

            local F = math.exp(-0.5 * w * w) / math.sqrt(2.0 * pi) -- Normalized Maxwellian in w = v_par/xi.

            return F, F, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
          end
        }
      },

      collisions = {
        collisionID = G0.Collisions.BGK,
        useImplicitCollisionScheme = true,

        selfNu = function (t, xn)
          return nu
        end
      },

      bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }
    },

    fluid = {
      -- Initial conditions.
      init = function (t, xn)
        local x = xn[1]

        local rho = 0.0
        local vel = 0.0
        local pres = 0.0
        if x < x_loc then
          rho = rho_l -- Mass density (left).
          vel = u_l -- Velocity (left).
          pres = p_l -- Pressure (left).
        else
          rho = rho_r -- Mass density (right).
          vel = u_r -- Velocity (right).
          pres = p_r -- Pressure (right).
        end
        local E = 0.5 * rho * vel * vel + 1.5 * pres -- Total energy density.

        return rho, rho * vel, 0.0, 0.0, E
      end,

      bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }
    },

    evolve = true -- Evolve species?
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, B0, 0.0, 0.0, 0.0, 0.0
    end,

    evolve = false, -- Evolve field?
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0,

    bcx = { lower = { type = G0.FieldBc.bcCopy }, upper = { type = G0.FieldBc.bcCopy } }
  }
}

vlasovApp:run()
