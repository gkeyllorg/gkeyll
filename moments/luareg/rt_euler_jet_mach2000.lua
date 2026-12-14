-- Mach 2000 jet for the Euler equations with the HLLC flux, the finite-volume counterpart of
-- vlasov/creg/rt_dg_euler_jet_mach2000_2x.c: the Mach 2000 jet of Section 4.4 of X. Zhang and C.-W.
-- Shu (2010), "On positivity-preserving high order discontinuous Galerkin schemes for compressible
-- Euler equations on rectangular meshes", Journal of Computational Physics 229: 8918-8934, on the
-- upper half of its domain with the ambient gas as X. Y. Hu, N. A. Adams and C.-W. Shu state them
-- (arXiv:1203.1540, Section 3.2). A gas at rest with (rho, p) = (0.5, 0.4127) and gamma = 5/3 fills
-- [0, 1] x [0, 0.25]; a jet with (rho, u, p) = (5, 800, 0.4127), Mach 2157 at its own sound speed
-- (derived), enters through x = 0 for y < 0.05; t_end = 0.001. The wall y = 0 reflects (the axis of
-- the jet), the upper edges copy, and the edge x = 0 holds the initial condition in its ghost
-- cells; the jet state is set for x < dx and y < 0.05, in those ghost cells and in the first column
-- of cells. There is no exact solution. The balance of the ram pressures in the frame of the head,
-- rho_jet (u_jet - v)^2 = rho_amb v^2, gives the estimate v = u_jet / (1 + sqrt(rho_amb /
-- rho_jet)) = 607.8 for the speed of the head (derived), which puts it at x = 0.6078 at t_end.
--
-- Figures of merit (320 x 80 cells, 333 steps): along the row of cells on the wall y = 0 the bow
-- shock, where the density falls through 1.25, is at x = 0.6919 and the head of the jet gas, where
-- it falls through 3.5, at x = 0.6351; the density lies in [0.0183, 20.67] and the pressure lies in
-- [0.0744, 1.683e5]. This Lua input reproduces the C run bit for bit.
local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
rho_amb = 0.5 -- Ambient fluid mass density.
p_amb = 0.4127 -- Ambient fluid pressure (and jet pressure).
rho_jet = 5.0 -- Jet fluid mass density.
u_jet = 800.0 -- Jet fluid velocity (x-direction).
y_jet = 0.05 -- Jet half-width.

-- Simulation parameters.
Nx = 320 -- Cell count (x-direction).
Ny = 80 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 0.25 -- Domain size (y-direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.001 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0 },
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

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

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcCopy } },
  },
}

-- Run application.
momentApp:run()
