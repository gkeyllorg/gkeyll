-- Blast wave on a polar grid with the DG special relativistic Euler solver (2x), an ideal gas, the
-- HLLC flux and the characteristic slope limiter: rt_dg_euler_axi_sedov_2x.c for the special
-- relativistic Euler equations, with a hundredth of its energy and ten times its duration. The
-- computational coordinates (r, theta) on [0.05, 1.15] x [0, pi / 2] are mapped to
-- x = r cos(theta), y = r sin(theta); the inner edge is a reflecting wall, the two edges in theta
-- are mirror edges of the topology, with reflecting conditions, and the outer edge copies, and the
-- evolved state is J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum in
-- the Cartesian components. A gas at rest with rho = 1, p = 1e-12, rho the rest-frame mass density,
-- and gas_gamma = 1.4 holds the energy 2.44816e-3 as internal energy (tau) of the innermost ring of
-- cells, whose pressure is then 1.021 (Theta = p / rho = 1.021): the quadrant of a blast of energy
-- E = 4 x 2.44816e-3 in the plane. The limiter acts on the state without the Jacobian, in the
-- frames of the centers of the cells; beyond a wall it reads extrapolated cell averages, with the
-- mirror image only for the momentum along the normal. The blast starts relativistic and slows into
-- the Newtonian regime, where the similarity solution of the point blast applies (L. I. Sedov; J.
-- R. Kamm and F. X. Timmes, "On efficient generation of numerically robust Sedov solutions",
-- LA-UR-07-2849): the shock is at R = (E t^2 / (alpha rho))^(1/4) = 0.9988 at t = 10, with alpha =
-- 0.984041, and moves at R / (2 t) = 0.0499; the density behind it is 6. The inner radius and the
-- relativistic start make it approximate. Figures of merit (serendipity p1, 100 x 16 cells, 3798
-- steps), from the cell averages of the primitive variables: the mean density of a ring falls
-- through 3.5 at r = 1.0056; the largest density of a cell is 4.717; the L1 error of the density of
-- the cells against the similarity solution is 10.5% of the summed exact density; the largest speed
-- is 0.0403; the cell values of the density at one radius differ over the angle by less than 1e-12;
-- the energy is 2.44816e-3 at t = 0, and D and tau change by less than 3e-13 of their initial
-- values. rt_dg_euler_axi_sedov_2x.c, on the same cells, has the ring density 3.5 at r = 1.0057,
-- the largest density 4.715 and the L1 error 10.8%.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Ambient rest-frame mass density.
p0 = 1.0e-12 -- Ambient fluid pressure.
E_blast = 2.44816e-3 -- Energy deposited in the innermost ring of cells.

-- Simulation parameters.
Nr = 100 -- Cell count (radial direction).
Ntheta = 16 -- Cell count (angular direction).
rmin = 0.05 -- Inner radius of the domain.
Lr = 1.1 -- Domain size (radial direction).
Ltheta = 0.5 * pi -- Domain size (angular direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = 10.0 -- Final simulation time.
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
      { lower = G0.Topology.Mirror, upper = G0.Topology.Mirror }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local r = math.sqrt(x * x + y * y)

      -- Area of the innermost ring of cells.
      local rout = rmin + Lr / Nr
      local area = 0.5 * Ltheta * (rout * rout - rmin * rmin)

      -- Ambient gas at rest; the innermost ring of cells holds the blast energy as internal energy.
      local rho, p = rho0, p0
      if r < rout then
        p = (gas_gamma - 1.0) * E_blast / area
      end

      -- Conserved state [D, S_x, S_y, S_z, tau] of the fluid at rest.
      return SrEuler.consVars(sr_euler, rho, p / rho, 0.0, 0.0, 0.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
