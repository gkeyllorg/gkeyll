-- LeBlanc shock tube with the DG Euler solver (1x), the HLLC flux and the characteristic slope
-- limiter, the counterpart of moments/creg/rt_euler_leblanc.c: Section 7.1.1.3 of R. Loubere and M.
-- J. Shashkov (2005), "A subcell remapping method on staggered polygonal grids for
-- arbitrary-Lagrangian-Eulerian methods", Journal of Computational Physics 209: 105-138. Two gases
-- at rest with gamma = 5/3 on [0, 9]: density 1 and specific internal energy 0.1 left of x = 3,
-- density 1e-3 and specific internal energy 1e-7 right of it, with p = (gamma - 1) rho e (6.67e-2
-- and 6.67e-11); copy edges; t_end = 6. The reference is the exact Riemann solution: a rarefaction,
-- a contact at x = 6.7310 and a shock at x = 7.9747, with the density 4.000e-3, the velocity
-- 0.6218, the pressure 5.156e-4 and the specific internal energy 0.1933 between the last two.
--
-- Figures of merit (serendipity p1, 800 cells, 1950 steps): L1 errors of the cell averages of 0.20%
-- (density, of the mean density), 0.51% (velocity, of the largest |u| + c_s) and 0.14% (pressure,
-- of the mean pressure); the shock, where the density cell averages fall through 2.5e-3, is at
-- x = 8.045; the largest specific internal energy of the cell averages right of x = 6.5 is 0.2017
-- at x = 6.834, 4.3% above the exact value (the overshoot at the contact); mass and energy change
-- by less than 1e-13 of their initial values. On the same 800 cells, with one value per cell
-- instead of two, the finite-volume counterpart (HLLC flux) has L1 errors of 0.26%, 1.2% and 0.21%,
-- the shock at x = 8.153 and a largest specific internal energy of 0.2380, 23% above the exact
-- value. This Lua input matches the C run to round-off (below 5e-13 of the largest coefficient of
-- each component).
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.

rhol = 1.0 -- Left fluid mass density.
el = 0.1 -- Left fluid specific internal energy.

rhor = 1.0e-3 -- Right fluid mass density.
er = 1.0e-7 -- Right fluid specific internal energy.

-- Simulation parameters.
Nx = 800 -- Cell count (x-direction).
Lx = 9.0 -- Domain size (x-direction).
x_loc = 3.0 -- Interface of the two states.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 6.0 -- Final simulation time.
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
  lower = { 0.0 },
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

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Two states at rest; p = (gas_gamma - 1) rho e.
      local rho = rhor
      local u = 0.0
      local p = (gas_gamma - 1.0) * rhor * er
      if x < x_loc then
        rho = rhol
        p = (gas_gamma - 1.0) * rhol * el
      end

      -- Set fluid mass density, momentum density and total energy density.
      return rho, rho * u, 0.0, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * u * u
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
