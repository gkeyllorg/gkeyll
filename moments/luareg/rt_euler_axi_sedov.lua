-- Sedov blast wave on a polar grid for the Euler equations, with the HLLC flux: the finite-volume
-- counterpart of vlasov/creg/rt_dg_euler_axi_sedov_2x.c, and the problem of rt_euler_sedov_2d on a
-- mapped grid. The computational coordinates (r, theta) on [0.05, 1.15] x [0, pi / 2] are mapped to
-- x = r cos(theta), y = r sin(theta); the inner edge and the two edges in theta reflect and the
-- outer edge copies. A gas at rest with rho = 1, p = 1e-12 and gamma = 1.4 holds the energy
-- 0.244816 as internal energy of the innermost ring of cells, whose area is that of the
-- straight-sided cells: the quadrant of a blast of energy E = 4 x 0.244816 in the plane, as in
-- rt_euler_sedov_2d. Exact solution of the point blast (the similarity solution of L. I. Sedov; J.
-- R. Kamm and F. X. Timmes, "On efficient generation of numerically robust Sedov solutions",
-- LA-UR-07-2849): the shock is at R = (E t^2 / (alpha rho))^(1/4) = 0.9988 at t = 1, with alpha =
-- 0.984041, and the density behind it is 6. The inner radius makes it approximate: the energy
-- starts in the ring 0.05 < r < 0.061 instead of a point, and the gas of r < 0.05, 0.25% of the gas
-- inside R, is absent. Figures of merit (100 x 16 cells, 544 steps): the mean density of a ring
-- falls through 3.5 at r = 1.0021; the largest density of a cell is 4.668; the L1 error of the
-- density of the cells against the similarity solution is 7.4% of the summed exact density; the
-- density of the cells at one radius differs over the angle by less than 5e-13; mass and energy
-- fall by 4.7e-4 and 2.5% of their initial values, in proportion to the time step (0.5% of the
-- energy at a quarter of it): the sweeps along r and theta take the metric terms of the cell in
-- turn, which cancel only when both start from the same state. This run matches the C run bit for
-- bit.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Ambient fluid mass density.
p0 = 1.0e-12 -- Ambient fluid pressure.
E_blast = 0.244816 -- Energy deposited in the innermost ring of cells.

-- Simulation parameters.
Nr = 100 -- Cell count (radial direction).
Ntheta = 16 -- Cell count (angular direction).
rmin = 0.05 -- Inner radius of the domain.
Lr = 1.1 -- Domain size (radial direction).
Ltheta = 0.5 * pi -- Domain size (angular direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = 1.0 -- Final simulation time.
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
  lower = { rmin, 0.0 },
  upper = { rmin + Lr, Ltheta },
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
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      local r = math.sqrt(x * x + y * y)

      -- Area of the innermost ring of cells (straight-sided cells).
      local rout = rmin + Lr / Nr
      local dtheta = Ltheta / Ntheta
      local area = 0.5 * Ntheta * math.sin(dtheta) * (rout * rout - rmin * rmin)

      -- Ambient gas at rest; the innermost ring of cells holds the blast energy as internal energy.
      local rho, p = rho0, p0
      if r < rout then
        p = (gas_gamma - 1.0) * E_blast / area
      end

      return rho, 0.0, 0.0, 0.0, p / (gas_gamma - 1.0)
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcWall } },
  },
}

-- Run application.
momentApp:run()
