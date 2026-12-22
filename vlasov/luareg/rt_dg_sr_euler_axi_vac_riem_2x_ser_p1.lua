-- Cylindrical expansion into a near vacuum on a polar grid with the DG special relativistic Euler
-- solver (2x), an ideal gas, the HLLC flux and the characteristic slope limiter:
-- rt_dg_euler_axi_vac_riem_2x.c for the special relativistic Euler equations, and
-- rt_dg_sr_euler_axi_sodshock_limited_2x.c with the outer gas close to vacuum. The computational
-- coordinates (r, theta) on [0.25, 1.25] x [0, 2 pi] are mapped to x = r cos(theta),
-- y = r sin(theta), with copy boundaries in r and periodic in theta, and the evolved state is
-- J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum in the Cartesian
-- components. (rho, v, p) = (3, 0, 3) inside r < 0.75 and (1e-6, 0, 1e-10) outside, with rho the
-- rest-frame mass density, gas_gamma = 1.4, t_end = 0.3. The inner gas expands outward behind a
-- shock in the outer gas, and a rarefaction runs inward. The limiter acts on the state without the
-- Jacobian, in the frames of the centers of the cells, and keeps the cell averages of the evolved
-- state. Exact properties of the axisymmetric solution, with c0^2 = gas_gamma p / (rho h) of the
-- inner gas (c0 = 0.5578, h = 1 + gas_gamma / (gas_gamma - 1) Theta, Theta = p / rho = 1): the gas
-- inside the head of the rarefaction, r = 0.75 - c0 t = 0.5827, is undisturbed; the gas that
-- started inside r = 0.75 keeps its p / rho^gamma as long as no shock forms in it. Figures of merit
-- (serendipity p1, 64 x 384 cells, 171 steps), from the cell averages of the primitive variables:
-- the expansions of D and tau at one radius differ over the angle by less than 3e-14 of their
-- largest value; the density of the cells lies in [1.0000e-6, 3.0004] and their pressure is at
-- least 1.0000e-10; in the cells wholly inside the head of the rarefaction the density differs from
-- 3 by at most 0.059; in the rings with density above 1e-2 (r < 1.047) p / rho^gamma is within 37%
-- of its initial value; the mean density of a ring is 0.3 at r = 0.9039; the largest radial speed
-- of a cell is 0.9688 (W = 4.03), and the outermost ring whose density differs from 1e-6 by more
-- than 1% ends at r = 1.172, so nothing has reached the outer edge, and D and tau change by less
-- than 3e-13 of their initial values.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rhol = 3.0 -- Inner rest-frame mass density.
pl = 3.0 -- Inner fluid pressure.
rhor = 1.0e-6 -- Outer rest-frame mass density.
pr = 1.0e-10 -- Outer fluid pressure.

-- Simulation parameters.
Nr = 64 -- Cell count (radial direction).
Ntheta = 384 -- Cell count (angular direction).
rmin = 0.25 -- Inner radius of the domain.
Lr = 1.0 -- Domain size (radial direction).
Ltheta = 2.0 * pi -- Domain size (angular direction).
rloc = 0.75 -- Fluid boundary (radial coordinate).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = 0.3 -- Final simulation time.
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
  lower = { rmin, 0.0 },
  upper = { rmin + Lr, Ltheta },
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
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,
    limitFluid = true, -- Characteristic slope limiter.

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local r = math.sqrt(x * x + y * y)

      -- Inner and outer states (fluid at rest).
      local rho, p = rhor, pr
      if r < rloc then
        rho, p = rhol, pl
      end

      return SrEuler.consVars(sr_euler, rho, p / rho, 0.0, 0.0, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
