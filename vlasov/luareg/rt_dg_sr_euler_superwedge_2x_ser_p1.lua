-- Supersonic relativistic flow over a 15 degree ramp with the DG special relativistic Euler solver
-- on a mapped grid (2x), an ideal gas, the HLLC flux and the characteristic slope limiter:
-- rt_dg_euler_superwedge_2x.c for the special relativistic Euler equations. The channel
-- [-0.1, 1] x [0, 0.55] has a ramp of angle theta = 15 degrees on its lower wall from x = 0, and
-- the map y = eta + (1 - eta / 0.55) x tan(theta) for x > 0 keeps the lines of constant x straight;
-- the evolved state is J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum
-- in the Cartesian components. A flow with (rho, v, p) = (1, 0.9, 0.05), rho the rest-frame mass
-- density, gas_gamma = 1.4, fills x < -0.05 and enters a gas at rest with rho = p = 1e-5; both
-- walls reflect and the edges in x copy; t_end = 6. Its sound speed is c_s = 0.2441
-- (c_s^2 = gas_gamma p / (rho h), h = 1 + gas_gamma / (gas_gamma - 1) p / rho) and its relativistic
-- Mach number 8.20 (M = (W v) / (W_s c_s), W_s = 1 / sqrt(1 - c_s^2)). The limiter acts on the
-- state without the Jacobian and keeps the cell averages of the evolved state. An oblique shock
-- attaches to the foot of the ramp with a uniform state behind it. Exact values, derived from the
-- relativistic Rankine-Hugoniot conditions of a stationary oblique shock (continuous rho u_n, rho h
-- u_n u_n + p and rho h W u_n with u = W v, so that h W and the tangential velocity are continuous;
-- A. Konigl (1980), "Relativistic gasdynamics in two dimensions", Phys. Fluids 23, 1083) with the
-- flow behind it along the ramp: the shock angle beta = 21.943 degrees, p2 = 0.53806 and rho2 =
-- 4.1067. The geometry of the DG solver is a C^1 cubic of the map, which rounds the foot of the
-- ramp over the neighbouring cells, so the figures are read in 0.3 < x < 0.9, from the cell
-- averages of the primitive variables. Figures of merit (serendipity p1, 100 x 50 cells, 2843
-- steps): the line through the heights at which the pressure of the cells of a column crosses
-- (p1 + p2) / 2 has the angle 21.923 degrees; between the ramp and the shock, leaving out the three
-- cells next to each, the pressure of the cells averages 0.53813 and lies in [0.53770, 0.53830],
-- and the density averages 4.1114 and lies in [4.0655, 4.1217]; the density of the cells on the
-- ramp averages 3.959.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rhol = 1.0 -- Left rest-frame mass density.
vl = 0.9 -- Left fluid velocity.
pl = 0.05 -- Left fluid pressure.
rhor = 1.0e-5 -- Right rest-frame mass density.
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
t_end = 6.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.

field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations (ideal gas, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Left state (supersonic) and right state (at rest).
      local rho, v, p = rhor, 0.0, pr
      if x < xloc then
        rho, v, p = rhol, vl, pl
      end

      local W = 1.0 / math.sqrt(1.0 - v * v) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau].
      return SrEuler.consVars(sr_euler, rho, p / rho, W * v, 0.0, 0.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
