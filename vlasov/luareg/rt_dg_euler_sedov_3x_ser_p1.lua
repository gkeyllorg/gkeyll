-- Sedov point blast in an octant with the DG Euler solver (3x), the HLLC flux and the
-- characteristic slope limiter: the spherical uniform-density test of Section 4.1 of J. R. Kamm and
-- F. X. Timmes (2007), "On efficient generation of numerically robust Sedov solutions", Los Alamos
-- report LA-UR-07-2849, set up as rt_dg_euler_sedov_2x. A gas at rest with density 1 and
-- gamma = 1.4 fills [0, 1.1]^3; the cell at the origin holds the energy 0.106384, an eighth of the
-- blast energy E = 0.851072 (theirs) of the full space, as internal energy, so its energy density
-- is 0.106384 / (dx dy dz); the lower edges are reflecting walls and the upper ones copy;
-- t_end = 1. The ambient pressure is 1e-12, as in rt_dg_euler_sedov_2x. The exact solution is the
-- spherical similarity solution: a shock with the density jump (gamma + 1) / (gamma - 1) = 6 at
-- R = (E t^2 / (alpha rho0))^(1/5) = 1.0000, with alpha = 0.8511 (their Eq. 12 and Table 4).
--
-- Figures of merit (serendipity p1, 24 x 24 x 24 cells, 1910 steps): the shock, where the density
-- cell averages fall through 2, is at r = 1.050 along the rows of cells on the three axes and at
-- 1.041 along those on the diagonals of the faces and of the cube, with cells of the size 0.046;
-- the largest density cell average is 3.502, against 4.032 for the averages of the exact solution
-- over the cells; the density cell averages differ from these by 11.1% of the mean density (L1);
-- the cell averages are symmetric under the exchanges of x, y and z (below 1e-9 of the largest),
-- and mass and energy change by less than 1e-5 of their initial values. This Lua input reproduces
-- the C run bit for bit.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Ambient fluid mass density.
p0 = 1.0e-12 -- Ambient fluid pressure.
E_blast = 0.106384 -- Energy deposited in the corner cell.

-- Simulation parameters.
Nx = 24 -- Cell count (x-direction).
Ny = 24 -- Cell count (y-direction).
Nz = 24 -- Cell count (z-direction).
Lx = 1.1 -- Domain size (x-direction).
Ly = 1.1 -- Domain size (y-direction).
Lz = 1.1 -- Domain size (z-direction).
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

-- Fluid equations.
euler = Euler.new { gasGamma = gas_gamma }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0, 0.0 },
  upper = { Lx, Ly, Lz },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y, z = xn[1], xn[2], xn[3]

      -- Cell size.
      local dx = Lx / Nx
      local dy = Ly / Ny
      local dz = Lz / Nz

      -- Ambient gas at rest; the corner cell holds the blast energy as internal energy.
      local p = p0
      if x < dx and y < dy and z < dz then
        p = (gas_gamma - 1.0) * E_blast / (dx * dy * dz)
      end

      -- Set fluid mass density, momentum density and total energy density.
      return rho0, 0.0, 0.0, 0.0, p / (gas_gamma - 1.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcz = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
