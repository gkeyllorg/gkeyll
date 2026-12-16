-- Noh's spherical implosion in an octant with the DG Euler solver (3x), the HLLC flux and the
-- characteristic slope limiter: W. F. Noh (1987), "Errors for calculations of strong shocks using
-- an artificial viscosity and an artificial heat flux", Journal of Computational Physics 72 (1):
-- 78-120, set up as rt_dg_euler_noh_2x. A gas of density 1 and pressure 1e-6 with gamma = 5/3 moves
-- toward the origin at unit speed on [0, 1]^3; the lower edges are reflecting walls and the upper
-- ones copy; t_end = 0.6. Exact solution: a shock at r = (gamma - 1) t / 2 = 0.2, the gas at rest
-- with density ((gamma + 1) / (gamma - 1))^3 = 64 behind it and density (1 + t/r)^2 ahead of it.
-- The copy edges are not the exact inflow: what they change moves inward at unit speed and stays in
-- x > 0.4, y > 0.4 or z > 0.4 (derived: 1 - t_end), so the figures are taken in r < 0.35.
--
-- Figures of merit (serendipity p1, 40 x 40 x 40 cells, 241 steps): over the 114 cells with centres
-- in r < 0.15 the density cell averages have the mean 60.59 and lie in [46.58, 71.53]; the shock,
-- where they fall through 40, is at r = 0.219 along the rows of cells on the three axes, at 0.212
-- along those on the diagonals of the faces and at 0.217 on the diagonal of the cube, with cells of
-- the size 0.025; over r < 0.35 they differ from the averages of the exact solution over the cells
-- by 19.7% of their mean (L1), and between r = 0.25 and 0.35 by up to 1.85. This Lua input gives
-- the same figures; the coefficients of its final state differ from those of the C run by less than
-- 1e-6.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
rho0 = 1.0 -- Fluid mass density.
u0 = 1.0 -- Inward radial fluid speed.
p0 = 1.0e-6 -- Fluid pressure.

-- Simulation parameters.
Nx = 40 -- Cell count (x-direction).
Ny = 40 -- Cell count (y-direction).
Nz = 40 -- Cell count (z-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.0 -- Domain size (y-direction).
Lz = 1.0 -- Domain size (z-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.6 -- Final simulation time.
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
      local r = math.sqrt(x * x + y * y + z * z)

      -- Uniform gas moving toward the origin.
      local rho = rho0
      local u = -u0 * x / r
      local v = -u0 * y / r
      local w = -u0 * z / r
      local p = p0

      -- Set fluid mass density, momentum density and total energy density.
      return rho, rho * u, rho * v, rho * w, p / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v + w * w)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcz = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
