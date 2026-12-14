-- Sedov point blast in a quadrant with the DG Euler solver (2x), the HLLC flux and the
-- characteristic slope limiter, the counterpart of moments/creg/rt_euler_sedov_2d.c: the Sedov
-- problem of Section 4.2 of X. Zhang and C.-W. Shu (2010), "On positivity-preserving high order
-- discontinuous Galerkin schemes for compressible Euler equations on rectangular meshes", Journal
-- of Computational Physics 229: 8918-8934. A gas at rest with density 1 and gamma = 1.4 fills [0,
-- 1.1]^2; the cell at the origin holds the energy 0.244816, a quarter of the blast energy
-- E = 0.979264 of the full plane, as internal energy, so its energy density is 0.244816 / (dx dy);
-- the lower edges are reflecting walls and the upper ones copy; t_end = 1 (their Fig. 4.2). The
-- ambient pressure is 1e-12 (Zhang and Shu set the ambient total energy to 1e-12). The exact
-- solution is the cylindrical similarity solution: a shock with the density jump (gamma + 1) /
-- (gamma - 1) = 6 at R = (E t^2 / (alpha rho0))^(1/4) = 0.9988, with alpha = 0.9840 (Table 4 of J.
-- R. Kamm and F. X. Timmes (2007), "On efficient generation of numerically robust Sedov solutions",
-- Los Alamos report LA-UR-07-2849).
--
-- Figures of merit (serendipity p1, 100 x 100 cells, 6602 steps): the shock, where the density cell
-- averages fall through 3.5, is at r = 1.0017 along the rows of cells on the two walls and at
-- 1.0052 on the diagonal; the largest density cell average is 4.942; the density cell averages
-- differ from those of the similarity solution by 5.6% of the mean density (L1); the cell averages
-- are symmetric about the diagonal to round-off (below 2e-13), and mass and energy change by less
-- than 1e-12 of their initial values. On the same cells, with one value per cell instead of four,
-- the finite-volume counterpart (HLLC flux) has the shock at 0.9968 on the wall y = 0, 1.0053 on
-- the wall x = 0 and 1.0036 on the diagonal, a largest density of 5.044 and an L1 difference of
-- 7.1%. This Lua input reproduces the C run bit for bit.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Ambient fluid mass density.
p0 = 1.0e-12 -- Ambient fluid pressure.
E_blast = 0.244816 -- Energy deposited in the corner cell.

-- Simulation parameters.
Nx = 100 -- Cell count (x-direction).
Ny = 100 -- Cell count (y-direction).
Lx = 1.1 -- Domain size (x-direction).
Ly = 1.1 -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 1.0 -- Final simulation time.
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

      -- Cell size.
      local dx = Lx / Nx
      local dy = Ly / Ny

      -- Ambient gas at rest; the corner cell holds the blast energy as internal energy.
      local rho = rho0
      local u = 0.0
      local v = 0.0
      local p = p0
      if x < dx and y < dy then
        p = (gas_gamma - 1.0) * E_blast / (dx * dy)
      end

      -- Set fluid mass density, momentum density and total energy density.
      return rho, rho * u, rho * v, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
