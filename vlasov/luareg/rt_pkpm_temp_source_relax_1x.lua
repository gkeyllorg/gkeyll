-- Relaxation of the temperature and of the pressure anisotropy under the BGK-form temperature
-- source nu_Q (f_M(n, u, T_Q) - f) and BGK self-collisions with the PKPM system of equations (1x,
-- normalized parallel velocity w = v_par/xi), explicit update.
-- Two homogeneous neutral species start as drifting bi-Maxwellians at T = 1 with T_par/T = 1.4 and
-- T_perp/T = 0.8. The source of the first has T_Q = 10 (heating, T_Q/T = 10 initially) and that of
-- the second T_Q = 0.1 (cooling). A static magnetic field along x sets the field direction. Source
-- rate 1 and collision frequency nu_c = 1 for both species, run for 5 relaxation times of the
-- source. The collisions are self-collisions only: the two species are independent cases sharing a
-- run, and the kinetic implicit BGK of the Vlasov tests of this family takes no cross collisions.
-- vlasov/creg/rt_vlasov_temp_source_relax_1x2v.c is the same case with the Vlasov solver in two
-- velocity dimensions (T = (T_xx + T_yy)/2, the collisions exchange energy between T_xx and T_yy)
-- where PKPM has three degrees of freedom (T = (T_par + 2 T_perp)/3): it checks the same rates on a
-- different system.
-- Figures of merit (2 x 48 cells, to t = 5): density and momentum are conserved to round-off (below
-- 2e-13) and the constraints stay at [1, 0, 1]. The collisions leave the temperature to the source:
-- it follows T_Q + (T_0 - T_Q) exp(-nu_Q t), 9.9394 and 0.10606 at t = 5, with T - T_Q decaying at
-- rate 1.0000. The pressure anisotropy p_par - p_perp decays at the summed rate nu_Q + nu_c, 2.0000
-- for both species, although the normalized distributions relax at nu_Q T_Q/T + nu_c. That rate
-- enters the explicit time step ((nu_Q T_Q/T + nu_c) dt = 0.35 at the start of the heated species),
-- where the anisotropy of that species departs from exp(-(nu_Q + nu_c) t) by 6.7e-4.

local Vlasov = G0.Vlasov

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass = 1.0 -- Species mass.
charge = 0.0 -- Species charge.

n0 = 1.0 -- Reference number density.
T0 = 1.0 -- Initial temperature.
Tpar_over_T = 1.4 -- Initial parallel temperature / temperature.
ux0 = 0.5 -- Flow velocity (x-direction, along the field).
uy0 = 0.3 -- Flow velocity (y-direction).
nu_Q = 1.0 -- Rate of the temperature source.
nu = 1.0 -- Collision frequency.
T_heat = 10.0 -- Temperature of the source of the heated species.
T_cool = 0.1 -- Temperature of the source of the cooled species.
B0 = 1.0 -- Magnetic field along x (sets the field direction b).

-- Derived physical quantities (using normalized code units).
Tperp_over_T = 0.5 * (3.0 - Tpar_over_T) -- Initial perpendicular temperature / temperature.

-- Simulation parameters.
Nx = 2 -- Cell count (configuration space: x-direction).
Nvx = 48 -- Cell count (velocity space: normalized parallel velocity w).
Lx = 2.5 -- Domain size (configuration space: x-direction).
vx_max = 8.0 -- Domain boundary (velocity space: w = v_par/xi).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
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
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Heated species.
  heat = Vlasov.PKPMSpecies.new {
    charge = charge, mass = mass,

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

            -- Bi-Maxwellian in w = v_par/xi: F has variance T_par/T and G = (T_perp/T) F.
            local F = math.exp(-w * w / (2.0 * Tpar_over_T)) / math.sqrt(2.0 * pi * Tpar_over_T)

            return F, Tperp_over_T * F, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
          end
        }
      },

      collisions = {
        collisionID = G0.Collisions.BGK,

        selfNu = function (t, xn)
          return nu
        end
      },

      sourceBGK = {
        rateProfile = function (t, xn)
          return nu_Q
        end,

        tempShape = function (t, xn)
          return T_heat
        end
      }
    },

    fluid = {
      -- Initial conditions.
      init = function (t, xn)
        local rho = mass * n0 -- Mass density.
        local E = 0.5 * rho * (ux0 * ux0 + uy0 * uy0) + 1.5 * n0 * T0 -- Total energy density.

        return rho, rho * ux0, rho * uy0, 0.0, E
      end
    },

    evolve = true -- Evolve species?
  },

  -- Cooled species.
  cool = Vlasov.PKPMSpecies.new {
    charge = charge, mass = mass,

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

            -- Bi-Maxwellian in w = v_par/xi: F has variance T_par/T and G = (T_perp/T) F.
            local F = math.exp(-w * w / (2.0 * Tpar_over_T)) / math.sqrt(2.0 * pi * Tpar_over_T)

            return F, Tperp_over_T * F, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
          end
        }
      },

      collisions = {
        collisionID = G0.Collisions.BGK,

        selfNu = function (t, xn)
          return nu
        end
      },

      sourceBGK = {
        rateProfile = function (t, xn)
          return nu_Q
        end,

        tempShape = function (t, xn)
          return T_cool
        end
      }
    },

    fluid = {
      -- Initial conditions.
      init = function (t, xn)
        local rho = mass * n0 -- Mass density.
        local E = 0.5 * rho * (ux0 * ux0 + uy0 * uy0) + 1.5 * n0 * T0 -- Total energy density.

        return rho, rho * ux0, rho * uy0, 0.0, E
      end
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
    mgnErrorSpeedFactor = 0.0
  }
}

vlasovApp:run()
