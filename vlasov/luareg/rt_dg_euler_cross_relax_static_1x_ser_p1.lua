-- Relaxation of a DG Euler fluid on a static fluid (1x, no field): the collisions with a species
-- that does not change.
-- Homogeneous electrons (density 1, T = 1, drifting at half their thermal speed) and neutrals (mass
-- 100, density 1000, T = 0.5, drifting at 0.1 of the electron thermal speed), both with gamma =
-- 5/3, with constant collision frequencies nu_en = 5 and nu_ne = (m_e n_e / (m_n n_n)) nu_en, so
-- that m_e n_e nu_en = m_n n_n nu_ne. The neutrals are a static fluid: they keep their initial
-- state and are written in frame 0 only. Their collisions are sources of the electrons, a friction
-- and a relaxation of the internal energy (see rt_dg_euler_cross_relax_1x_ser_p1.lua, in which both
-- species evolve and exchange in the stages). They are taken in the source steps of the staggered
-- operator split, which a run without a field takes for them alone; each source step integrates
-- them exactly, with the rates of the state before it. What the electrons exchange with the
-- neutrals leaves the run: the electron momentum and energy are not conserved.
-- Figures of merit (2 cells, to t = 2, 22 steps with nu_en dt between 0.37 and 0.49): the electron
-- mass is conserved exactly. The drift difference u_e - u_n is exp(-nu_en t) of its initial value
-- at every step to round-off (below 5e-15), and ends at 4.5400e-5 of it. The electron temperature
-- equals that of the source steps of the uniform state, each over the time tau,
--   e' = exp(-lam tau) e + [(1 - exp(-lam tau)) / lam] (C + P),   e = (3/2) n_e T_e,
--   lam = 2 nu_en m_e / (m_e + m_n),   C = 3 n_e nu_en m_e T_n / (m_e + m_n),
-- with P = n_e nu_en m_e m_n / (m_e + m_n) times the average of |u_e - u_n|^2 over the step, to
-- round-off (below 1e-14). It follows the solution of the equations to 1.9e-5 (the frictional
-- heating enters at its average over each step) and ends at 0.95395.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
mass_elc = 1.0 -- Electron mass.
mass_neut = 100.0 -- Neutral mass.

n0 = 1.0 -- Electron number density.
nn = 1000.0 -- Neutral number density.
Te = 1.0 -- Electron temperature.
Tn = 0.5 -- Neutral temperature.
gas_gamma = 5.0 / 3.0 -- Adiabatic index of the fluid species.
nu_en = 5.0 -- Electron-neutral collision frequency.
nu_ne = (mass_elc * n0 / (mass_neut * nn)) * nu_en -- Neutral-electron collision frequency.

-- Derived physical quantities (using normalized code units).
vte = math.sqrt(Te / mass_elc) -- Electron thermal velocity.
ue = 0.5 * vte -- Electron drift velocity.
un = 0.1 * vte -- Neutral drift velocity.

-- Simulation parameters.
Nx = 2 -- Cell count (configuration space: x-direction).
Lx = 0.8 -- Domain size (configuration space: x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 2.0 -- Final simulation time.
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

  -- Electrons (adiabatic fluid, HLLC fluxes by default): they collide with the neutrals through
  -- the exchange.
  elc = Vlasov.FluidSpecies.new {
    charge = 0.0, mass = mass_elc,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions.
    init = function (t, xn)
      local rho = mass_elc * n0 -- Electron mass density.
      local E = 0.5 * rho * ue * ue + n0 * Te / (gas_gamma - 1.0) -- Electron total energy density.

      return rho, rho * ue, 0.0, 0.0, E
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "neut" },
      collideWithCrossNu = {
        {
          crossNu = function (t, xn)
            return nu_en
          end
        }
      }
    }
  },

  -- Neutrals (adiabatic fluid, static): the electrons collide with them through the exchange.
  neut = Vlasov.FluidSpecies.new {
    charge = 0.0, mass = mass_neut,
    equation = Euler.new { gasGamma = gas_gamma },
    evolve = false, -- Evolve species?

    -- Initial conditions.
    init = function (t, xn)
      local rho = mass_neut * nn -- Neutral mass density.
      local E = 0.5 * rho * un * un + nn * Tn / (gas_gamma - 1.0) -- Neutral total energy density.

      return rho, rho * un, 0.0, 0.0, E
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "elc" },
      collideWithCrossNu = {
        {
          crossNu = function (t, xn)
            return nu_ne
          end
        }
      }
    }
  },

  skipField = true,
}

vlasovApp:run()
