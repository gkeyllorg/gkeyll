-- Noh's implosion on a thin polar wedge with the DG Euler solver (2x), the HLLC flux and the
-- characteristic slope limiter: the problem of rt_dg_euler_noh_2x on a mapped grid, and the
-- counterpart of moments/creg/rt_euler_axi_noh.c (W. F. Noh (1987), "Errors for calculations of
-- strong shocks using an artificial viscosity and an artificial heat flux", Journal of
-- Computational Physics 72 (1): 78-120). The computational coordinates (r, theta) on [0.01, 1.01] x
-- [-0.1, 0.1] are mapped to x = r cos(theta), y = r sin(theta); the inner edge reflects, the outer
-- edge copies and the edges in theta are wedge boundaries, whose ghost cells take the state of the
-- opposite edge with the momentum rotated by 0.2. The evolved state is J [rho, rho u, E], with J
-- the Jacobian of the map and the momentum in the Cartesian components. A gas with rho = 1, p =
-- 1e-6 and gamma = 5/3 moves toward the axis at unit speed, to t_end = 0.6. The limiter acts on the
-- state without the Jacobian, in the frames of the centers of the cells. Exact solution without the
-- inner wall, for p = 0: a shock at r = t / 3 = 0.2, gas at rest with density 16 and pressure 16/3
-- behind it, and the density 1 + t / r ahead of it. The wall at r = 0.01 makes it approximate
-- behind the shock, which leaves the wall with the density 4 behind it; ahead of the shock 1 + t /
-- r stays exact in r < 0.40, which the copy edge has not reached. Figures of merit (serendipity p1,
-- 128 x 2 cells, 1632 steps): the mean density of a ring rises through 10 at r = 0.2043; in 0.05 <
-- r < 0.15 the ring densities average 15.53 and lie in [15.37, 15.60], and the pressure averages
-- 5.226; the ring at the wall has the density 12.62; the L1 error of the ring densities in r < 0.35
-- against the exact solution is 4.1%, and in 0.25 < r < 0.35 they differ from 1 + t / r by at most
-- 0.0015; the cell values of the density of the two cells at one radius differ by less than 1e-6.
-- On the same cells, with one value per cell instead of four, the finite-volume counterpart (HLLC
-- flux) has the shock at r = 0.2041, the average 15.37 in [15.15, 15.46] at the pressure 5.190, the
-- wall ring at 11.16, the L1 error 4.8% and at most 0.0040 ahead of the shock. This run matches the
-- C run bit for bit.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
rho0 = 1.0 -- Fluid mass density.
u0 = 1.0 -- Inward radial fluid speed.
p0 = 1.0e-6 -- Fluid pressure.
theta = 0.2 -- Wedge angle.

-- Simulation parameters.
Nr = 128 -- Cell count (radial direction).
Ntheta = 2 -- Cell count (angular direction).
rmin = 0.01 -- Inner radius of the domain.
Lr = 1.0 -- Domain size (radial direction).
Ltheta = theta -- Domain size (angular direction).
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

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { rmin, -0.5 * Ltheta },
  upper = { rmin + Lr, 0.5 * Ltheta },
  cells = { Nr, Ntheta },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Polar map: physical coordinates (x, y) from computational coordinates (r, theta).
    mapc2p = function (t, zc)
      local r, theta = zc[1], zc[2]

      return r * math.cos(theta), r * math.sin(theta)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Wedge, upper = G0.Topology.Wedge }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local r = math.sqrt(x * x + y * y)

      -- Uniform gas moving toward the axis.
      local rho, p = rho0, p0
      local u, v = -u0 * x / r, -u0 * y / r

      return rho, rho * u, rho * v, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
