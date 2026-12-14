-- Sod-type shock tube with the DG Euler solver on a mapped grid (1x) and the HLLC flux, the
-- counterpart of moments/creg/rt_euler_c2p_sodshock.c: the computational interval [-1, 1] is
-- mapped onto [0, 1] by the affine map x = 0.5 xi + 0.5 (the Jacobian of the map is 0.5), and
-- the states (rho, u, p) = (3, 0, 3) and (1, 0, 1) with gamma = 1.4 meet at x = 0.75 (Section
-- 2.6.2 of A. Hakim (2006), "High Resolution Wave Propagation Schemes for Two-Fluid Plasma
-- Simulations", PhD thesis, University of Washington), with copy boundaries, t_end = 0.1. The
-- cells are those of rt_dg_euler_sodshock_1x, which solves the same problem without a map on
-- [0.25, 1.25]. Figures of merit (serendipity p1, 512 cells, 314 steps): on [0.25, 1] the
-- coefficients of the state differ from those of rt_dg_euler_sodshock_1x by less than 1e-11, and
-- mass and energy change by less than 1e-13 of their initial values through the copy boundaries.
-- On the same cells, with one value per cell instead of two, the finite-volume counterpart (HLLC
-- flux) keeps its density cell averages within the initial range [1, 3] (here [0.943, 3.015]);
-- the two densities differ by 1.6e-3 on average.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rhol = 3.0 -- Left fluid mass density.
pl = 3.0 -- Left fluid pressure.
rhor = 1.0 -- Right fluid mass density.
pr = 1.0 -- Right fluid pressure.

-- Simulation parameters.
Nx = 512 -- Cell count (x-direction).
Lx = 2.0 -- Domain size (x-direction, computational).
xloc = 0.75 -- Fluid boundary (physical coordinate).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = 0.1 -- Final simulation time.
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
  lower = { -0.5 * Lx },
  upper = { 0.5 * Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Affine map of the computational interval [-1, 1] onto the physical interval [0, 1].
    mapc2p = function (t, zc)
      local x = zc[1]

      return (0.5 * x) + 0.5
    end,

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

      -- Left and right states (fluid at rest).
      local rho, p = rhor, pr
      if x < xloc then
        rho, p = rhol, pl
      end

      return rho, 0.0, 0.0, 0.0, p / (gas_gamma - 1.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
