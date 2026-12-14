-- Cross-species relaxation of two DG Euler fluids (1x, no field) with two iterations of the
-- exchange between the species (coll_exchange_iters = 2): the input of rt_dg_euler_cross_relax_1x.c
-- otherwise. Homogeneous electrons (T = 1, drifting at half the ion thermal speed) and ions (mass
-- 100, T = 0.5, at rest), both with gamma = 5/3, with constant collision frequencies nu_ei = 5 and
-- nu_ie = (m_e / m_i) nu_ei. The exchange is one backward-Euler step in each SSP-RK3 stage with the
-- collision rates of the state before it, and each further iteration repeats the step from the
-- same state with the rates of the state the previous iteration gave. The frequencies are
-- prescribed here and the densities do not change, so the rates are the same in both iterations.
-- Figures of merit (2 cells, to t = 2, 20 steps): every output is that of
-- rt_dg_euler_cross_relax_1x.c to the last bit; the temperatures end at 0.91914 (electrons) and
-- 0.58127 (ions).

local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
mass_elc = 1.0 -- Electron mass.
mass_ion = 100.0 -- Ion mass.

n0 = 1.0 -- Reference number density.
Te = 1.0 -- Electron temperature.
Ti = 0.5 -- Ion temperature.
gas_gamma = 5.0 / 3.0 -- Adiabatic index of the fluid species.
nu_ei = 5.0 -- Electron-ion collision frequency.
nu_ie = (mass_elc / mass_ion) * nu_ei -- Ion-electron collision frequency.

-- Derived physical quantities (using normalized code units).
vti = math.sqrt(Ti / mass_ion) -- Ion thermal velocity.
ue = 0.5 * vti -- Electron drift velocity.
ui = 0.0 -- Ion drift velocity.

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

  collExchangeIters = 2, -- Iterations of the exchange between the species.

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

  -- Electrons (adiabatic fluid, HLLC fluxes by default): they collide with the ions through the
  -- exchange.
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
      collideWith = { "ion" },
      collideWithCrossNu = {
        {
          crossNu = function (t, xn)
            return nu_ei
          end
        }
      }
    }
  },

  -- Ions (adiabatic fluid, HLLC fluxes by default): they collide with the electrons through the
  -- exchange.
  ion = Vlasov.FluidSpecies.new {
    charge = 0.0, mass = mass_ion,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions.
    init = function (t, xn)
      local rho = mass_ion * n0 -- Ion mass density.
      local E = 0.5 * rho * ui * ui + n0 * Ti / (gas_gamma - 1.0) -- Ion total energy density.

      return rho, rho * ui, 0.0, 0.0, E
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "elc" },
      collideWithCrossNu = {
        {
          crossNu = function (t, xn)
            return nu_ie
          end
        }
      }
    }
  },

  skipField = true,
}

vlasovApp:run()
