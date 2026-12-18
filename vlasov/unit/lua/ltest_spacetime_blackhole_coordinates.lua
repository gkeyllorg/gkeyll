-- Test the "coordinates" key of Spacetime.BlackHole: each coordinate system builds a spacetime,
-- with and without the keys it takes, and a name that is not a coordinate system is an error that
-- lists the names.

local Vlasov = G0.Vlasov

for _, coordinates in ipairs({ "kerr-schild", "boyer-lindquist", "isotropic" }) do
  local ok = pcall(
    Vlasov.Spacetime.BlackHole.new, { mass = 1.0, spin = 0.5, coordinates = coordinates }
  )
  assert(ok, coordinates .. " did not build a spacetime")
end

for _, coordinates in ipairs({ "boyer-lindquist", "isotropic" }) do
  local ok = pcall(
    Vlasov.Spacetime.BlackHole.new,
    { mass = 1.0, spin = 0.5, coordinates = coordinates, excisionRadius = 3.0 }
  )
  assert(ok, coordinates .. " with excisionRadius did not build a spacetime")
end

assert(pcall(Vlasov.Spacetime.BlackHole.new, { }), "the default did not build a spacetime")

for _, coordinates in ipairs({ "schwarzschild", "bl" }) do
  local ok, err = pcall(Vlasov.Spacetime.BlackHole.new, { coordinates = coordinates })
  assert(not ok, coordinates .. " is not a coordinate system")
  assert(string.find(err, "boyer-lindquist", 1, true), "the error does not list the names")
end
