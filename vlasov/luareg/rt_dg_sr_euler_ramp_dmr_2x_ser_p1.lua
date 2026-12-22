-- Double Mach reflection of a relativistic Mach 10 shock from a 30 degree ramp with the DG special
-- relativistic Euler solver on a mapped grid (2x), an ideal gas, the HLLC flux and the
-- characteristic slope limiter: rt_dg_euler_ramp_dmr_2x.c for the special relativistic Euler
-- equations, with the states of the relativistic double Mach reflection of W. Zhang and A. I.
-- MacFadyen (2006), "RAM: A relativistic adaptive mesh refinement hydrodynamics code", Astrophys.
-- J. Suppl. Ser. 164, 255. The channel [-0.3, 1.3] x [0, 1.5] has a ramp of angle
-- theta = 30 degrees on its lower wall from x = 0, and the map
-- y = eta + (1 - eta / 1.5) x tan(theta) for x > 0 keeps the lines of constant x straight; the
-- evolved state is J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum in
-- the Cartesian components. A gas at rest with (rho, p) = (1.4, 0.0025), rho the rest-frame mass
-- density, and gas_gamma = 1.4, of sound speed c1 = 0.04984 (c_s^2 = gas_gamma p / (rho h),
-- h = 1 + gas_gamma / (gas_gamma - 1) p / rho), lies ahead of a planar shock of speed
-- V_s = 10 c1 = 0.49844 at x = -0.1. The state behind the shock, derived from the relativistic
-- Rankine-Hugoniot conditions of the moving shock, is (rho, v, p) = (8.5635, 0.4247, 0.3808). The
-- floor, the ramp and the upper wall reflect, the inflow edge holds the state behind the shock (a
-- fixed-function edge) and the outflow edge copies. The limiter acts on the state without the
-- Jacobian and keeps the cell averages of the evolved state. The shock reaches the foot of the ramp
-- at t = 0.2006 and is at x = -0.1 + V_s t = 1 at t_end = 1.1 / V_s = 2.2069 (exact). The
-- reflection has no exact solution: a reflected shock from the foot of the ramp with a second
-- triple point on it, and a Mach stem on the ramp ahead of the incident shock. The geometry of the
-- DG solver is a C^1 cubic of the map, which rounds the foot of the ramp over the neighbouring
-- cells, so the figures are read away from it. Figures of merit (serendipity p1, 160 x 150 cells,
-- 849 steps), from the cell averages of the primitive variables: the density of the top row of
-- cells falls through 4.982, the mean of the two sides of the shock, at x = 1.0044; that of the row
-- of cells on the ramp at x = 1.0856, the foot of the Mach stem; the largest density of the cells
-- with x > 0.5 is 19.73, at (0.905, 0.539), near the ramp; the cells of the inflow column keep the
-- state behind the shock to round-off (below 2e-14).

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rhor = 1.4 -- Rest-frame mass density ahead of the shock.
pr = 0.0025 -- Fluid pressure ahead of the shock.
mach = 10.0 -- Mach number of the shock.
theta = 30.0 * pi / 180.0 -- Ramp angle.

-- Derived physical quantities (using normalized code units).
hr = 1.0 + gas_gamma * pr / ((gas_gamma - 1.0) * rhor) -- Specific enthalpy (ahead).
cs = math.sqrt(gas_gamma * pr / (rhor * hr)) -- Sound speed ahead of the shock.
vs = mach * cs -- Speed of the shock.
-- The state behind the shock, from the relativistic Rankine-Hugoniot conditions of a shock of
-- speed vs = 10 cs into the gas ahead of it.
rhol = 8.5635459181381783 -- Rest-frame mass density behind the shock.
pl = 0.38076591923751602 -- Fluid pressure behind the shock.
vl = 0.4246701497151828 -- Fluid velocity behind the shock.

-- Simulation parameters.
Nx = 160 -- Cell count (x-direction).
Ny = 150 -- Cell count (y-direction).
Lx = 1.6 -- Domain size (x-direction).
Ly = 1.5 -- Domain size (y-direction).
xlower = -0.3 -- Lower edge of the domain (x-direction).
xloc = -0.1 -- Initial position of the shock (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = (1.0 - xloc) / vs -- Final simulation time (the shock at x = 1).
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
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- States behind the shock (moving) and ahead of it (at rest).
      local rho, v, p = rhor, 0.0, pr
      if x < xloc then
        rho, v, p = rhol, vl, pl
      end

      local W = 1.0 / math.sqrt(1.0 - v * v) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau].
      return SrEuler.consVars(sr_euler, rho, p / rho, W * v, 0.0, 0.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
