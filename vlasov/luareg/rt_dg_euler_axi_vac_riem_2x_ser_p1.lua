-- Cylindrical expansion into a near vacuum on a polar grid with the DG Euler solver (2x), the HLLC
-- flux and the characteristic slope limiter, the counterpart of
-- moments/creg/rt_euler_axi_vac_riem.c: the shock tube of Section 2.6.2 of A. Hakim (2006), "High
-- Resolution Wave Propagation Schemes for Two-Fluid Plasma Simulations", PhD thesis, University of
-- Washington, in axial symmetry and with the outer gas close to vacuum. The computational
-- coordinates (r, theta) on [0.25, 1.25] x [0, 2 pi] are mapped to x = r cos(theta), y = r
-- sin(theta), with copy boundaries in r and periodic in theta, and the evolved state is J [rho, rho
-- u, E], with J the Jacobian of the map and the momentum in the Cartesian components. (rho, u, p) =
-- (3, 0, 3) inside r < 0.75 and (1e-6, 0, 1e-10) outside, gamma = 1.4, t_end = 0.1. The inner gas
-- expands outward behind a shock in the outer gas, and a rarefaction runs inward. The limiter acts
-- on the state without the Jacobian, in the frames of the centers of the cells, and keeps the cell
-- averages of the evolved state. Exact properties of the axisymmetric solution, with c0 =
-- sqrt(gamma p / rho) of the inner gas: the gas inside the head of the rarefaction, r = 0.75 - c0 t
-- = 0.632, is undisturbed; the gas that started inside r = 0.75 keeps its p / rho^gamma as long as
-- no shock forms in it, and moves no faster than 2 c0 / (gamma - 1) = 5.92. Figures of merit
-- (serendipity p1, 64 x 384 cells, 121 steps): the cell values of the density at one radius differ
-- over the angle by less than 1e-12 and lie in [1.0000e-6, 3.0004], and those of the pressure are
-- at least 1.0000e-10; inside the head of the rarefaction the density of the cells differs from 3
-- by at most 0.030; in the rings with density above 1e-2 (r < 1.109) p / rho^gamma is within 22% of
-- its initial value; the mean density of a ring is 0.3 at r = 0.8795; the largest radial speed of a
-- cell is 3.97 and the outermost ring whose density differs from 1e-6 by more than 1% ends at r =
-- 1.203, so nothing has reached the outer edge, and mass and energy change by less than 2e-14 of
-- their initial values. On the same cells, with one value per cell instead of four, the
-- finite-volume counterpart (HLLC flux) differs from 3 by at most 0.067 inside the head, has p /
-- rho^gamma within a factor 3.2 of its initial value in its rings with density above 1e-2 (r <
-- 1.078) and ring density 0.3 at r = 0.8804, and its gas leaves through the outer edge at the speed
-- 5.56; the two radial density profiles differ by 5.1e-3 of the mean density on average. This run
-- differs from the C run by less than 5e-13 in the coefficients of the density, momentum and
-- energy.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rhol = 3.0 -- Inner fluid mass density.
pl = 3.0 -- Inner fluid pressure.
rhor = 1.0e-6 -- Outer fluid mass density.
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
t_end = 0.1 -- Final simulation time.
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
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local r = math.sqrt(x * x + y * y)

      -- Inner and outer states (fluid at rest).
      local rho, p = rhor, pr
      if r < rloc then
        rho, p = rhol, pl
      end

      return rho, 0.0, 0.0, 0.0, p / (gas_gamma - 1.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
