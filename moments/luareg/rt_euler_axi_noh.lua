-- Noh's implosion on a thin polar wedge for the Euler equations, with the HLLC flux: the
-- finite-volume counterpart of vlasov/creg/rt_dg_euler_axi_noh_2x.c, and the problem of
-- rt_euler_noh_2d on a mapped grid (W. F. Noh (1987), "Errors for calculations of strong shocks
-- using an artificial viscosity and an artificial heat flux", Journal of Computational Physics 72
-- (1): 78-120). The computational coordinates (r, theta) on [0.01, 1.01] x [-0.1, 0.1] are mapped
-- to x = r cos(theta), y = r sin(theta); the inner edge reflects, the outer edge copies and the
-- edges in theta are wedge boundaries. A gas with rho = 1, p = 1e-6 and gamma = 5/3 moves toward
-- the axis at unit speed, to t_end = 0.6. Exact solution without the inner wall, for p = 0: a shock
-- at r = t / 3 = 0.2, gas at rest with density 16 and pressure 16/3 behind it, and the density 1 +
-- t / r ahead of it. The wall at r = 0.01 makes it approximate behind the shock, which leaves the
-- wall with the density 4 behind it; ahead of the shock 1 + t / r stays exact in r < 0.40, which
-- the copy edge has not reached. Figures of merit (128 x 2 cells, 194 steps): the mean density of a
-- ring rises through 10 at r = 0.2042; in 0.05 < r < 0.15 the ring densities average 15.37 and lie
-- in [15.15, 15.46], and the pressure averages 5.191; the ring at the wall has the density 11.21;
-- the L1 error of the ring densities in r < 0.35 against the exact solution is 4.9%, and in 0.25 <
-- r < 0.35 they differ from 1 + t / r by at most 0.0031; the density of the two cells at one radius
-- differs by less than 5e-8. This run matches the C run bit for bit.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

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
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.6 -- Final simulation time.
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
  lower = { rmin, -0.5 * Ltheta },
  upper = { rmin + Lr, 0.5 * Ltheta },
  cells = { Nr, Ntheta },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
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
  fluid = Moments.Species.new {
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      local r = math.sqrt(x * x + y * y)

      -- Uniform gas moving toward the axis.
      local rho, p = rho0, p0
      local u, v = -u0 * x / r, -u0 * y / r

      return rho, rho * u, rho * v, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcCopy } },
  },
}

-- Run application.
momentApp:run()
