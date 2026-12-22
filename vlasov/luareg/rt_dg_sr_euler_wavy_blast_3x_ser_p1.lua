-- Spherical blast in a closed cube with the DG special relativistic Euler solver on a mapped grid
-- (3x), an ideal gas, the HLLC flux and the characteristic slope limiter:
-- rt_dg_euler_wavy_blast_3x.c for the special relativistic Euler equations. The unit cube is mapped
-- onto itself by the non-orthogonal sinusoidal map of rt_dg_euler_wavy_free_stream_3x,
-- x = u + a sin(2 pi u) sin(2 pi v) sin(2 pi w), y = v + a sin(2 pi u) sin(4 pi v) sin(2 pi w),
-- z = w + a sin(2 pi u) sin(2 pi v) sin(4 pi w), a = 0.03, with reflecting walls on its six faces;
-- the evolved state is J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum
-- in the Cartesian components. A gas at rest with the rest-frame mass density 1 and gas_gamma = 1.4
-- has the pressure 1 (Theta = p / rho = 1) in a sphere of radius 0.1 around the centre of the cube
-- and 1e-5 around it, the ratio of the pressures of rt_dg_euler_wavy_blast_3x.c; t_end = 1.25, when
-- the shock is about to reach the walls. The slope limiter limits the physical state at the nodes
-- with the characteristics of the directions of the map. The blast starts relativistic and slows
-- into the Newtonian regime, where it tends to the spherical similarity solution of the point blast
-- (J. R. Kamm and F. X. Timmes (2007), "On efficient generation of numerically robust Sedov
-- solutions", Los Alamos report LA-UR-07-2849) with the energy of the sphere.
--
-- Figures of merit (serendipity p1, 32 x 32 x 32 cells, 253 steps), the density of a cell being the
-- cell average of the rest-frame density of the primitive variables over the computational cell,
-- against the average of the similarity solution over the same cell: the integrated energy (tau) at
-- t = 0 exceeds that of the ambient gas by 0.01043 (4/3 pi 0.1^3 1 / 0.4 = 0.01047 for the sphere),
-- which puts the shock of the similarity solution at R = (E t^2 / (alpha rho))^(1/5) = 0.4533,
-- alpha = 0.851072; the density of the cells differs from that of the similarity solution by 10.5%
-- of the mean density (L1, weighted with the cell volumes); the largest is 3.315 and the smallest
-- 0.0140, against 3.770 for the largest of the similarity solution; the largest speed is 0.121; D
-- and tau are conserved to round-off (below 3e-14 of their initial values).

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Rest-frame mass density.
p_in = 1.0 -- Fluid pressure inside the sphere.
p_out = 1.0e-5 -- Fluid pressure outside the sphere.
r_blast = 0.1 -- Radius of the sphere.

-- Simulation parameters.
Nx = 32 -- Cell count (x-direction).
Ny = 32 -- Cell count (y-direction).
Nz = 32 -- Cell count (z-direction).
L = 1.0 -- Domain size (every direction).
map_amp = 0.03 -- Amplitude of the sinusoidal map.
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
  lower = { 0.0, 0.0, 0.0 },
  upper = { L, L, L },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Non-orthogonal sinusoidal map of the cube onto itself.
    mapc2p = function (t, zc)
      local u, v, w = zc[1], zc[2], zc[3]
      local k = 2.0 * pi / L
      local su, sv, sw = math.sin(k * u), math.sin(k * v), math.sin(k * w)

      return u + map_amp * su * sv * sw, v + map_amp * su * math.sin(2.0 * k * v) * sw,
        w + map_amp * su * sv * math.sin(2.0 * k * w)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y, z = xn[1] - 0.5 * L, xn[2] - 0.5 * L, xn[3] - 0.5 * L

      -- Gas at rest with a sphere of high pressure around the centre of the cube.
      local r = math.sqrt(x * x + y * y + z * z)
      local p = r < r_blast and p_in or p_out

      -- Conserved state [D, S_x, S_y, S_z, tau] of the fluid at rest.
      return SrEuler.consVars(sr_euler, rho0, p / rho0, 0.0, 0.0, 0.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
    bcz = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
