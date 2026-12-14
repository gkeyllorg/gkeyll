-- Electrostatic shock with weak LBO self-collisions with the PKPM system of equations (1x,
-- normalized parallel velocity w = v_par/xi), with the setup of
-- vlasov/creg/rt_vlasov_es_shock_lbo_1x1v.c.
-- Half domain: a plasma (m_i/m_e = 100, Te/Ti = 4) flowing at Mach 2 toward a reflecting wall at
-- x = 0 piles up against its own reflection and launches a shock back upstream. The inflow boundary
-- at x = Lx holds the upstream state fixed (reservoir). Ions slower than the shock potential are
-- reflected ahead of it. A uniform magnetic field along x sets the field direction. LBO
-- self-collisions act on both species (nu_ee = 0.002 omega_pe); they exchange parallel and
-- perpendicular energy, as in Vlasov with three velocity dimensions (rt_vlasov_es_shock_lbo_1x1v
-- has one, and its front, located the same way, is faster: 0.89 c_s).
-- Figures of merit at t_end (96 cells, 16 electron and 32 ion velocity cells), the front being
-- where the potential crosses half its jump: front at x = 48.8 lambda_D, speed 0.81 c_s; downstream
-- density 2.55 n0; potential jump across the front e*dphi/Te = 1.43; density ahead of the front
-- 1.41 n0 with mean flow -0.66 c_s; downstream temperatures 1.56 Te for the electrons and 0.68 Te
-- for the ions.

local Vlasov = G0.Vlasov

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 / 25.0 -- Permeability of free space (speed of light = 5 vte).
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
mass_ion = 100.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.

n0 = 1.0 -- Reference number density.
Te_over_Ti = 4.0 -- Electron temperature / ion temperature.
mach_num = 2.0 -- Mach number of the inflow (relative to the ion sound speed).
B0 = 1.0 -- Magnetic field along x (sets the field direction b).

-- Derived physical quantities (using normalized code units).
Te = 1.0 * charge_ion -- Electron temperature.
Ti = Te / Te_over_Ti -- Ion temperature.

vte = math.sqrt(Te / mass_elc) -- Electron thermal velocity.
vti = math.sqrt(Ti / mass_ion) -- Ion thermal velocity.
cs = math.sqrt(Te / mass_ion) -- Ion sound speed.
Vx_drift = -mach_num * cs -- Drift velocity of the inflow (x-direction).

lambda_D = math.sqrt(epsilon0 * Te / (n0 * charge_ion * charge_ion)) -- Electron Debye length.
omega_pe = math.sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_elc)) -- Electron plasma frequency.

nu_ee = 0.002 * omega_pe -- Electron-electron collision frequency.
nu_ii = nu_ee * math.sqrt(mass_elc / mass_ion) * math.pow(Ti / Te, 1.5) -- Ion-ion collision frequency.

-- Simulation parameters.
Nx = 96 -- Cell count (configuration space: x-direction).
Nvx_elc = 16 -- Cell count (electron velocity space: normalized parallel velocity w).
Nvx_ion = 32 -- Cell count (ion velocity space: normalized parallel velocity w).
Lx = 192.0 * lambda_D -- Domain size (configuration space: x-direction).
vx_max_elc = 6.0 -- Domain boundary (electron velocity space: w = v_par/xi).
vx_max_ion = 16.0 -- Domain boundary (ion velocity space: w = v_par/xi).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 600.0 / omega_pe -- Final simulation time.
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

  -- Electrons.
  elc = Vlasov.PKPMSpecies.new {
    charge = charge_elc, mass = mass_elc,

    kinetic = {
      -- Velocity space grid.
      lower = { -vx_max_elc },
      upper = { vx_max_elc },
      cells = { Nvx_elc },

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
          return nu_ee
        end
      },

      -- Reflecting wall at x = 0, the upstream state held fixed at x = Lx.
      bcx = {
        lower = {
          type = G0.SpeciesBc.bcReflect
        },
        upper = {
          type = G0.SpeciesBc.bcFixedFunc
        }
      }
    },

    fluid = {
      -- Initial conditions.
      init = function (t, xn)
        local rho = mass_elc * n0 -- Electron mass density.
        local ux = Vx_drift -- Electron drift.
        local E = 0.5 * rho * ux * ux + 1.5 * rho * vte * vte -- Electron total energy density.

        return rho, rho * ux, 0.0, 0.0, E
      end,

      -- Reflecting wall at x = 0, the upstream state held fixed at x = Lx.
      bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcFixedFunc } }
    },

    evolve = true -- Evolve species?
  },

  -- Ions.
  ion = Vlasov.PKPMSpecies.new {
    charge = charge_ion, mass = mass_ion,

    kinetic = {
      -- Velocity space grid.
      lower = { -vx_max_ion },
      upper = { vx_max_ion },
      cells = { Nvx_ion },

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
          return nu_ii
        end
      },

      -- Reflecting wall at x = 0, the upstream state held fixed at x = Lx.
      bcx = {
        lower = {
          type = G0.SpeciesBc.bcReflect
        },
        upper = {
          type = G0.SpeciesBc.bcFixedFunc
        }
      }
    },

    fluid = {
      -- Initial conditions.
      init = function (t, xn)
        local rho = mass_ion * n0 -- Ion mass density.
        local ux = Vx_drift -- Ion drift.
        local E = 0.5 * rho * ux * ux + 1.5 * rho * vti * vti -- Ion total energy density.

        return rho, rho * ux, 0.0, 0.0, E
      end,

      -- Reflecting wall at x = 0, the upstream state held fixed at x = Lx.
      bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcFixedFunc } }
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
      return 0.0, 0.0, 0.0, B0, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcSymWall }, upper = { type = G0.FieldBc.bcCopy } }, -- Symmetry boundary and open boundary (x-direction).

    evolve = true, -- Evolve field?
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0
  }
}

vlasovApp:run()
