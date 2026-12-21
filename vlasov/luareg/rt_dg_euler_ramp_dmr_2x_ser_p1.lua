-- Double Mach reflection of a Mach 10 shock from a 30 degree ramp with the DG Euler solver on a
-- mapped grid (2x), the HLLC flux and the characteristic slope limiter, the counterpart of
-- moments/creg/rt_euler_ramp_dmr.c: the physical problem behind the test of P. Woodward and P.
-- Colella (1984), "The numerical simulation of two-dimensional fluid flow with strong shocks",
-- Journal of Computational Physics 54 (1): 115-173, who compute it in the frame of the ramp. The
-- channel [-0.3, 1.3] x [0, 1.5] has a ramp of angle theta = 30 degrees on its lower wall from x =
-- 0, and the map y = eta + (1 - eta / 1.5) x tan(theta) for x > 0 keeps the lines of constant x
-- straight; the evolved state is J [rho, rho u, E], with J the Jacobian of the map and the momentum
-- in the Cartesian components. A gas at rest with (rho, p) = (1.4, 1) and gamma = 1.4, of sound
-- speed c1 = 1, lies ahead of a planar shock of Mach number M = 10 at x = -0.1. The state behind
-- the shock, derived from the Rankine-Hugoniot relations rho2 / rho1 = (gamma + 1) M^2 / ((gamma -
-- 1) M^2 + 2), p2 / p1 = 1 + 2 gamma (M^2 - 1) / (gamma + 1) and u2 = M c1 (1 - rho1 / rho2), is
-- (rho, u, p) = (8, 8.25, 116.5). The floor, the ramp and the upper wall reflect, the inflow edge
-- holds the state behind the shock (a fixed-function edge) and the outflow edge copies. The limiter
-- acts on the state without the Jacobian and keeps the cell averages of the evolved state. The
-- shock reaches the foot of the ramp at t = 0.01 and is at x = -0.1 + 10 t = 1 at t_end = 0.11
-- (exact). The reflection has no exact solution: a reflected shock from the foot of the ramp with a
-- second triple point on it, and a Mach stem on the ramp ahead of the incident shock. The geometry
-- of the DG solver is a C^1 cubic of the map, which rounds the foot of the ramp over the
-- neighbouring cells, so the figures are read away from it. Figures of merit (serendipity p1, 192 x
-- 180 cells, 1145 steps): the density of the top row of cells falls through 4.7, the mean of the
-- two sides of the shock, at x = 1.0029; that of the row of cells on the ramp at x = 1.1322, the
-- foot of the Mach stem; the largest density of the cells with x > 0.5 is 16.65, at (0.888, 0.526),
-- near the ramp; the cells of the inflow column keep the state behind the shock to round-off. With
-- twice the cells per direction and one value per cell instead of four, the finite-volume
-- counterpart (HLLC flux) has the shock at x = 1.0013, the Mach stem at x = 1.1335 and the largest
-- density 17.95 at (0.906, 0.526); its density, averaged over the cells of this grid, differs by
-- 0.60% of the mean density on average. This run gives the same figures; the cell values of the
-- density differ from those of the C run by less than 1e-6 on average and by less than 1e-3 in
-- every cell, the most in a cell of the incident shock near the upper wall.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rhor = 1.4 -- Fluid mass density ahead of the shock.
pr = 1.0 -- Fluid pressure ahead of the shock.
mach = 10.0 -- Mach number of the shock.
theta = 30.0 * pi / 180.0 -- Ramp angle.

-- Derived physical quantities (using normalized code units).
cs = math.sqrt(gas_gamma * pr / rhor) -- Sound speed ahead of the shock.
us = mach * cs -- Speed of the shock.
rhol = rhor * (gas_gamma + 1.0) * mach * mach / ((gas_gamma - 1.0) * mach * mach + 2.0) -- Fluid mass density behind the shock.
pl = pr * (1.0 + 2.0 * gas_gamma * (mach * mach - 1.0) / (gas_gamma + 1.0)) -- Fluid pressure behind the shock.
ul = us * (1.0 - rhor / rhol) -- Fluid velocity behind the shock.

-- Simulation parameters.
Nx = 192 -- Cell count (x-direction).
Ny = 180 -- Cell count (y-direction).
Lx = 1.6 -- Domain size (x-direction).
Ly = 1.5 -- Domain size (y-direction).
xlower = -0.3 -- Lower edge of the domain (x-direction).
xloc = -0.1 -- Initial position of the shock (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = 0.11 -- Final simulation time.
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
  lower = { xlower, 0.0 },
  upper = { xlower + Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Channel with a ramp on its lower wall from x = 0: physical coordinates (x, y) from
    -- computational coordinates (x, y), with the lines of constant x straight.
    mapc2p = function (t, zc)
      local x, y = zc[1], zc[2]

      local xp, yp = x, y

      if x > 0.0 then
        local yb = math.tan(theta) * x
        local a = (Ly - yb) / Ly

        yp = a * y + yb
      end

      return xp, yp
    end,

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
      local x = xn[1]

      -- States behind the shock (moving) and ahead of it (at rest).
      local rho, u, p = rhor, 0.0, pr
      if x < xloc then
        rho, u, p = rhol, ul, pl
      end

      return rho, rho * u, 0.0, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * u * u
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
