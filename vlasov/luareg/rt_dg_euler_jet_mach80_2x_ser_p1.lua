-- Mach 80 jet with the DG Euler solver (2x), the HLLC flux and the characteristic slope limiter,
-- the counterpart of moments/creg/rt_euler_jet_mach80.c: the upper half of the Mach 80 jet of
-- Section 4.4 of X. Zhang and C.-W. Shu (2010), "On positivity-preserving high order discontinuous
-- Galerkin schemes for compressible Euler equations on rectangular meshes", Journal of
-- Computational Physics 229: 8918-8934. The ambient density 0.5 is the one X. Y. Hu, N. A. Adams
-- and C.-W. Shu (arXiv:1203.1540, Section 3.2) state for the Mach 2000 jet of that section; the
-- preprint of Zhang and Shu prints 5. A gas at rest with (rho, p) = (0.5, 0.4127) and gamma = 5/3
-- fills [0, 2] x [0, 0.5]; a jet with (rho, u, p) = (5, 30, 0.4127), Mach 80.9 at its own sound
-- speed (derived), enters through x = 0 for y < 0.05; t_end = 0.07. The wall y = 0 reflects (the
-- axis of the jet), the upper edges copy, and the edge x = 0 holds in its ghost cells the initial
-- state of the first column of cells, where the jet state is set for y < 0.05. There is no exact
-- solution. The balance of the ram pressures in the frame of the head, rho_jet
-- (u_jet - v)^2 = rho_amb v^2, gives the estimate v = u_jet / (1 + sqrt(rho_amb / rho_jet)) = 22.79
-- for the speed of the head (derived), which puts it at x = 1.5955 at t_end.
--
-- Figures of merit (serendipity p1, 320 x 80 cells, 2021 steps): along the row of cells on the wall
-- y = 0 the bow shock, where the density cell averages fall through 1.25, is at x = 1.716 and the
-- head of the jet gas, where they fall through 3.5, at x = 1.618; the density cell averages lie in
-- [0.0384, 27.28] and the pressure cell averages in [0.4127, 241.9]. On the same cells, with one
-- value per cell instead of four, the finite-volume counterpart (HLLC flux) has the bow shock at
-- x = 1.713, the head at 1.634, densities in [0.0820, 23.18] and pressures in [0.2407, 226.8]. This
-- Lua input reproduces the C run bit for bit.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
rho_amb = 0.5 -- Ambient fluid mass density.
p_amb = 0.4127 -- Ambient fluid pressure (and jet pressure).
rho_jet = 5.0 -- Jet fluid mass density.
u_jet = 30.0 -- Jet fluid velocity (x-direction).
y_jet = 0.05 -- Jet half-width.

-- Simulation parameters.
Nx = 320 -- Cell count (x-direction).
Ny = 80 -- Cell count (y-direction).
Lx = 2.0 -- Domain size (x-direction).
Ly = 0.5 -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.07 -- Final simulation time.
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
  lower = { 0.0, 0.0 },
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      -- Cell size (x-direction).
      local dx = Lx / Nx

      -- Ambient gas at rest.
      local rho = rho_amb
      local u = 0.0
      local v = 0.0
      local p = p_amb

      -- Jet state below x = dx, which the fixed edge holds in the ghost cells of x = 0.
      if x < dx and y < y_jet then
        rho = rho_jet
        u = u_jet
      end

      -- Set fluid mass density, momentum density and total energy density.
      return rho, rho * u, rho * v, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
