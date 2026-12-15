-- Mach 8 flow over a 15 degree ramp with the DG Euler solver on a mapped grid (2x), the HLLC flux
-- and the characteristic slope limiter, the counterpart of moments/creg/rt_euler_superwedge.c,
-- whose map, states and boundaries it takes. The channel [-0.1, 1] x [0, 0.55] has a ramp of angle
-- theta = 15 degrees on its lower wall from x = 0, and the map y = eta + (1 - eta / 0.55) x
-- tan(theta) for x > 0 keeps the lines of constant x straight; the evolved state is J [rho, rho u,
-- E], with J the Jacobian of the map and the momentum in the Cartesian components. A Mach 8 flow,
-- (rho, u, p) = (1, 8 sqrt(gamma), 1) with gamma = 1.4, fills x < -0.05 and enters a gas at rest
-- with rho = p = 1e-5; both walls reflect and the edges in x copy. The limiter acts on the state
-- without the Jacobian and keeps the cell averages of the evolved state. An oblique shock attaches
-- to the foot of the ramp with a uniform state behind it. Exact values, derived from the
-- oblique-shock relations tan(theta) = 2 cot(beta) (Mn^2 - 1) / (M^2 (gamma + cos(2 beta)) + 2), p2
-- / p1 = 1 + 2 gamma (Mn^2 - 1) / (gamma + 1) and rho2 / rho1 = (gamma + 1) Mn^2 / ((gamma - 1)
-- Mn^2 + 2) with Mn = M sin(beta) and M = 8: the shock angle beta = 20.860 degrees, p2 = 9.3013 and
-- rho2 = 3.7126. The geometry of the DG solver is a C^1 cubic of the map, which rounds the foot of
-- the ramp over the neighbouring cells, so the figures are read in 0.3 < x < 0.9. Figures of merit
-- (serendipity p1, 100 x 50 cells, about 5450 steps): the line through the heights at which the
-- pressure of the cells of a column crosses (1 + p2) / 2 has the angle 20.830 degrees; between the
-- ramp and the shock, leaving out the three cells next to each, the pressure of the cells averages
-- 9.3081 and lies in [9.3015, 9.3133], and the density averages 3.7147 and lies in [3.6749,
-- 3.7229]; the density of the cells on the ramp averages 3.648. With twice the cells per direction
-- and one value per cell instead of four, the finite-volume counterpart (HLLC flux) has the angle
-- 20.834 degrees, the averages 9.3073 and 3.7180, and 3.575 on the ramp. This run gives the same
-- figures; the cell values of the density differ from those of the C run by less than 1e-6 on
-- average and by less than 1e-3 in every cell, the most in a cell of the shock near the outflow
-- edge.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rhol = 1.0 -- Left fluid mass density.
ul = 8.0 * math.sqrt(1.4) -- Left fluid velocity.
pl = 1.0 -- Left fluid pressure.
rhor = 1.0e-5 -- Right fluid mass density.
pr = 1.0e-5 -- Right fluid pressure.
theta = 15.0 * pi / 180.0 -- Wedge angle.

-- Simulation parameters.
Nx = 100 -- Cell count (x-direction).
Ny = 50 -- Cell count (y-direction).
Lx = 1.1 -- Domain size (x-direction).
Ly = 0.55 -- Domain size (y-direction).
xlower = -0.1 -- Lower edge of the domain (x-direction).
xloc = -0.05 -- Fluid boundary (x-direction).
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
    -- Channel with a ramp on its lower wall from x = 0, with the lines of constant x straight.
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

      -- Left state (supersonic) and right state (at rest).
      local rho, u, p = rhor, 0.0, pr
      if x < xloc then
        rho, u, p = rhol, ul, pl
      end

      return rho, rho * u, 0.0, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * u * u
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
