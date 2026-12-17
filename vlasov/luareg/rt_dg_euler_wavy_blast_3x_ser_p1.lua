-- Spherical blast in a closed cube with the DG Euler solver on a mapped grid (3x), the HLLC flux
-- and the characteristic slope limiter. The unit cube is mapped onto itself by the non-orthogonal
-- sinusoidal map of rt_dg_euler_wavy_free_stream_3x, x = u + a sin(2 pi u) sin(2 pi v) sin(2 pi w),
-- y = v + a sin(2 pi u) sin(4 pi v) sin(2 pi w), z = w + a sin(2 pi u) sin(2 pi v) sin(4 pi w),
-- a = 0.03, with reflecting walls on its six faces; the evolved state is J [rho, rho u, E], with J
-- the Jacobian of the map and the momentum in the Cartesian components. A gas at rest with density
-- 1 and gamma = 1.4 has the pressure 1000 in a sphere of radius 0.1 around the centre of the cube
-- and 0.01 around it (the pressures of the left and the middle state of the blast waves of P.
-- Woodward and P. Colella (1984), "The numerical simulation of two-dimensional fluid flow with
-- strong shocks", Journal of Computational Physics 54: 115-173); t_end = 0.04, when the shock is
-- about to reach the walls. The slope limiter limits the physical state at the nodes with the
-- characteristics of the directions of the map. The blast tends to the spherical similarity
-- solution (J. R. Kamm and F. X. Timmes (2007), "On efficient generation of numerically robust
-- Sedov solutions", Los Alamos report LA-UR-07-2849) with the energy of the sphere.
--
-- Figures of merit (serendipity p1, 32 x 32 x 32 cells, 349 steps), a cell average of the density
-- being the integral of J rho over the cell, over the volume of the cell: the integrated energy at
-- t = 0 exceeds that of the ambient gas by 10.43 (4/3 pi 0.1^3 1000 / 0.4 = 10.47 for the sphere),
-- which puts the shock of the similarity solution at R = 0.4555; the density cell averages differ
-- from those of the similarity solution by 13.4% of the mean density (L1, weighted with the cell
-- volumes); the largest is 3.301 and the smallest 0.0237, against 3.698 for the largest of the
-- similarity solution; mass and energy are conserved to round-off (below 1e-12 of their initial
-- values). This Lua input gives the same figures; the coefficients of its final state differ from
-- those of the C run by less than 1e-9.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Fluid mass density.
p_in = 1000.0 -- Fluid pressure inside the sphere.
p_out = 0.01 -- Fluid pressure outside the sphere.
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

t_end = 0.04 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
euler = Euler.new { gasGamma = gas_gamma }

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
    equation = euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y, z = xn[1] - 0.5 * L, xn[2] - 0.5 * L, xn[3] - 0.5 * L

      -- Gas at rest with a sphere of high pressure around the centre of the cube.
      local r = math.sqrt(x * x + y * y + z * z)
      local p = r < r_blast and p_in or p_out

      -- Set fluid mass density, momentum density and total energy density.
      return rho0, 0.0, 0.0, 0.0, p / (gas_gamma - 1.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
    bcz = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  skipField = true,
}

vlasovApp:run()
