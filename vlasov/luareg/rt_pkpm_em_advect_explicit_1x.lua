-- Advection in specified electromagnetic fields with the PKPM system of equations (1x, normalized
-- parallel velocity w = v_par/xi), the counterpart of vlasov/creg/rt_vlasov_em_advect_1x3v.c. The
-- initial conditions follow entry JE32 of Ammar's Simulation Journal
-- (https://ammar-hakim.org/sj/je/je32/je32-vlasov-test-ptcl.html), rotated so that the oscillating
-- electric field E_z = cos(omega t) is along z and the background magnetic field B_0 = 1 along x;
-- omega = 0.5 Omega_c with Omega_c = q B_0 / m the cyclotron frequency, the non-resonant case. The
-- fields are external and the species does not feed back on them. LBO self-collisions at nu = 0.1
-- Omega_c act on the species; they conserve its momentum and leave the bulk velocity unchanged.
-- The fluid-field coupling is advanced explicitly within the SSP-RK3 step.
-- The bulk velocity follows the exact single-particle solution u_y = A (cos(omega t) - cos(Omega_c
-- t)), u_z = A (sin(Omega_c t) - (omega / Omega_c) sin(omega t)) with A = Omega_c (q / m) E_0 /
-- (Omega_c^2 - omega^2): at t = 10, u_y = 1.49698 and u_z = 0.08608.
-- Figures of merit (2 x 8 cells, Omega_c dt = 0.088): at t = 10, u_y = 1.49665 and u_z = 0.08587
-- (errors -3.3e-4 and -2.1e-4). SSP-RK3 slightly damps the gyration and the bulk kinetic energy it
-- removes appears as heat: the temperature ends at 1.0004. The Vlasov test with the same collisions
-- is exact to 1.0e-6.

local Vlasov = G0.Vlasov

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.

vt = 1.0 -- Thermal velocity.
n0 = 1.0 -- Reference number density.
B0 = 1.0 -- Reference magnetic field strength.
omega = 0.5 -- Oscillating field frequency normalized to cyclotron frequency.
nu = 0.1 -- Collision frequency normalized to cyclotron frequency.

-- Simulation parameters.
Nx = 2 -- Cell count (configuration space: x-direction).
Nvx = 8 -- Cell count (velocity space: normalized parallel velocity w).
Lx = 2.0 * pi -- Domain size (configuration space: x-direction).
vx_max = 8.0 -- Domain boundary (velocity space: w = v_par/xi).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 10.0 -- Final simulation time.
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

  useExplicitSources = true,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coordinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Electrons.
  elc = Vlasov.PKPMSpecies.new {
    charge = charge_elc, mass = mass_elc,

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
        collisionID = G0.Collisions.LBO,

        selfNu = function (t, xn)
          return nu
        end
      }
    },

    fluid = {
      -- Initial conditions.
      init = function (t, xn)
        local rho = mass_elc * n0 -- Electron mass density.
        local E = 1.5 * n0 * mass_elc * vt * vt -- Electron total energy density (at rest).

        return rho, 0.0, 0.0, 0.0, E
      end
    },

    evolve = true -- Evolve species?
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    externalFieldInit = function (t, xn)
      local Ez = math.cos(omega * t) -- External electric field (z-direction).

      return 0.0, 0.0, Ez, B0, 0.0, 0.0
    end,
    evolveExternalField = true,

    evolve = false, -- Evolve field?
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0
  }
}

vlasovApp:run()
