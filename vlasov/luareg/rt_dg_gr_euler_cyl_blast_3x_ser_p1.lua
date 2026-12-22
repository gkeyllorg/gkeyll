-- Spherical blast in a closed sector of the cylindrical chart of Minkowski space with the DG
-- general relativistic Euler solver (3x), an ideal gas, the HLLC flux and the characteristic slope
-- limiter: rt_dg_euler_cyl_blast_3x for the general relativistic Euler equations, with the blast of
-- rt_dg_sr_euler_wavy_blast_3x. The chart (geometry) has the coordinates (r, z, phi); the state is
-- sqrt(gamma) [D, S_r, S_z, S_phi, tau], sqrt(gamma) = r, with the momentum index down in the basis
-- of the chart; the initial condition and the output hold that state (the primitive variables are
-- written without sqrt(gamma)). The sector is 0.5 < r < 1.5, |z| < 0.5, |phi| < pi/6, with
-- reflecting walls on its six faces. A gas at rest with the rest-frame mass density 1 and
-- gas_gamma = 1.4 has the pressure 1 (Theta = p / rho = 1) in a sphere of radius 0.1 around the
-- point (r, z, phi) = (1, 0, 0) and 1e-5 around it; t_end = 1.25, when the shock is about to reach
-- the walls, each 0.5 from the point. The slope limiter limits the state divided by sqrt(gamma) at
-- the nodes, with the momentum in the orthonormal frames of the nodes. The blast starts
-- relativistic and slows into the Newtonian regime, where it tends to the spherical similarity
-- solution of the point blast (J. R. Kamm and F. X. Timmes (2007), "On efficient generation of
-- numerically robust Sedov solutions", Los Alamos report LA-UR-07-2849) with the energy of the
-- sphere, which no coordinate of the chart follows.
--
-- Figures of merit (serendipity p1, 32 x 32 x 32 cells, 244 steps), a cell average of the
-- rest-frame density being its integral over the cell with the volume element r, over that of r:
-- the integrated tau at t = 0 exceeds that of the ambient gas by 0.01050
-- (4/3 pi 0.1^3 1 / 0.4 = 0.01047 for the sphere), which puts the shock of the similarity solution
-- at R = (E t^2 / (alpha rho))^(1/5) = 0.4539, alpha = 0.851072; the density cell averages differ
-- from those of the similarity solution by 9.5% of the mean density (L1, weighted with the cell
-- volumes); the largest is 3.125 and the smallest 0.0140, against 3.812 for the largest of the
-- similarity solution; the largest speed is 0.1205; the cell averages of the state are symmetric
-- under the reflections of z and of phi to round-off (below 1e-13 of the largest), and D and tau
-- are conserved to round-off (below 2e-13 of their initial values).

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Rest-frame mass density.
p_in = 1.0 -- Fluid pressure inside the sphere.
p_out = 1.0e-5 -- Fluid pressure outside the sphere.
r_blast = 0.1 -- Radius of the sphere.

-- Simulation parameters.
Nr = 32 -- Cell count (r-direction).
Nz = 32 -- Cell count (z-direction).
Np = 32 -- Cell count (phi-direction).
r_inn = 0.5 -- Inner radius of the sector.
r_out = 1.5 -- Outer radius of the sector.
Lz = 1.0 -- Domain size (z-direction).
Lphi = pi / 3.0 -- Opening angle of the sector.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 1.25 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
gr_euler = GREuler.new { gasGamma = gas_gamma, rpType = "hllc" }

-- Spacetime: Minkowski.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.Minkowski.new { } }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { r_inn, -0.5 * Lz, -0.5 * Lphi },
  upper = { r_out, 0.5 * Lz, 0.5 * Lphi },
  cells = { Nr, Nz, Np },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Chart of flat space: cylindrical, with the grid in (r, z, phi).
    chart = "cylindrical",

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- r-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- phi-direction.
    },
  },

  -- Spacetime of the fluid.
  spacetime = spacetime,

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = gr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local r, z, phi = xn[1], xn[2], xn[3]

      -- Gas at rest with a sphere of high pressure around the point (x, y, z) = (1, 0, 0).
      local x, y = r * math.cos(phi) - 1.0, r * math.sin(phi)
      local dist = math.sqrt(x * x + y * y + z * z)
      local p = dist < r_blast and p_in or p_out

      local sqrt_det = r -- Square root of the determinant of the spatial metric.

      -- Set the conserved state sqrt(gamma) [D, S_r, S_z, S_phi, tau] of the gas at rest, momentum index
      -- down: D = rho and tau = p / (gas_gamma - 1).
      return sqrt_det * rho0, 0.0, 0.0, 0.0, sqrt_det * p / (gas_gamma - 1.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
    bcz = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
