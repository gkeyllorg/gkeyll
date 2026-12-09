-- Gkyl ------------------------------------------------------------------------
--
-- Jenkins helper: evaluate regression results written by
-- 'gkeyll runregression run ... check' and fail (os.exit(1)) if any test
-- did not pass, unless it has an active candidate acknowledgment.
--
-- Usage: gkeyll ci/jenkins/check_regression_results.lua <resultsDir> [ackFile] [summaryFile] [baselineResultsDir]
--   <resultsDir>  the gkeyll-results/ directory written by 'runregression
--                 configure' (i.e. <prefix>/gkeyll-results).
--   [ackFile]     optional path to a text file listing tests (one per line,
--                 '#' comments allowed) whose diff is expected/acknowledged for
--                 this candidate and should not fail the build. A test may be
--                 named as stored in the database ("moments/creg/rt_euler_sodshock"),
--                 as "<layer>/<basename>" ("moments/rt_euler_sodshock"), or by
--                 basename alone. See ci/jenkins/expected_regression_diffs.txt.
--   [summaryFile] optional machine-readable pass/acknowledged/failure counts.
--   [baselineResultsDir] when supplied, a numerical comparison failure for a
--                 test absent from this baseline results database is reported
--                 as candidate-only rather than failing CI. Execution errors
--                 for candidate-only tests still fail CI.
--
--    _______     ___
-- + 6 @ |||| # P ||| +
--------------------------------------------------------------------------------

local sql = require "sqlite3"

local LAYERS = { "moments", "vlasov", "gyrokinetic", "pkpm" }

local statusToString = {
   [-6] = "crash", [-5] = "no_output", [-4] = "compile_fail", [-3] = "timeout", [-2] = "create", [-1] = "skip",
   [0] = "fail", [1] = "pass",
}
-- Statuses that block a candidate build unless explicitly acknowledged.
local BAD_STATUSES = { [0] = true, [-3] = true, [-4] = true, [-5] = true, [-6] = true }

local resultsDir = GKYL_COMMANDS_L[1]
local ackFile = GKYL_COMMANDS_L[2]
local summaryFile = GKYL_COMMANDS_L[3]
local baselineResultsDir = GKYL_COMMANDS_L[4]

if not resultsDir then
   print("Usage: gkeyll check_regression_results.lua <resultsDir> [ackFile] [summaryFile] [baselineResultsDir]")
   os.exit(1)
end

-- Only an explicitly supplied, frozen file may authorize numerical or layout differences.
local acked = {}
if ackFile and ackFile ~= "" then
   local file = assert(io.open(ackFile, "r"), "Cannot read explicit acknowledgment input")
   for line in file:lines() do
      local name = line:gsub("#.*$", ""):match("^%s*(.-)%s*$")
      if name ~= "" then acked[name] = true end
   end
   file:close()
end

-- Record test names from the baseline's most recent C-regression run. The
-- candidate check has no accepted output for a test introduced by the PR, so
-- its otherwise expected comparison failure must not block the build.
local baselineTests = {}
if baselineResultsDir then
   for _, layer in ipairs(LAYERS) do
      local dbPath = string.format("%s/%s/regressiondb", baselineResultsDir, layer)
      local f = io.open(dbPath, "r")
      if f then
         f:close()
         local conn = sql.open(dbPath)
         local guid = conn:rowexec("select guid from RegressionMeta order by rowid desc limit 1")
         if guid then
            local names, nrows = conn:exec(string.format(
               "select name from RegressionData where guid=='%s'", guid))
            baselineTests[layer] = {}
            for i = 1, nrows do baselineTests[layer][names.name[i]] = true end
         end
         conn:close()
      end
   end
end

local function isCandidateOnly(layer, name)
   return baselineResultsDir and baselineTests[layer] and not baselineTests[layer][name]
end

local npass, ackedHits, candidateOnly, unacked = 0, {}, {}, {}
local layerCounts = {}  -- layerCounts[layer] = { passed, acked, failed }

-- Count aliases across the actual result inventory before accepting short names.
local aliases = {}
for _, layer in ipairs(LAYERS) do
   local path = string.format("%s/%s/regressiondb", resultsDir, layer)
   local file = io.open(path, "r")
   if file then
      file:close()
      local db = sql.open(path)
      local guid = db:rowexec("select guid from RegressionMeta order by rowid desc limit 1")
      if guid then
         local names, count = db:exec(string.format("select distinct name from RegressionData where guid=='%s'", guid))
         for i = 1, count do
            local name = names.name[i]
            local base = name:match("([^/]+)$")
            for _, alias in ipairs({name, layer .. "/" .. base, base}) do
               aliases[alias] = aliases[alias] or {}
               aliases[alias][name] = true
            end
         end
      end
      db:close()
   end
end
local function isAcked(layer, name)
   local base = name:match("([^/]+)$") or name
   for _, alias in ipairs({name, layer .. "/" .. base, base}) do
      if acked[alias] and aliases[alias] then
         local count = 0
         for _ in pairs(aliases[alias]) do count = count + 1 end
         if count == 1 then return true end
      end
   end
   return false
end
local observations, ackedDetails = {}, {}

-- Per-file comparison lines from the stored run log, for the CI report.
local function comparisonLines(runlog, maxLines)
   local lines = {}
   local body = runlog and runlog:match("%-%-%- Comparison failures %-%-%-\n(.*)$")
   if body then
      for line in body:gmatch("[^\n]+") do
         if line:match("^GKEYLL_COMPARISON_V1=") then break end
         if #lines >= maxLines then table.insert(lines, "..."); break end
         table.insert(lines, line)
      end
   end
   return lines
end

for _, layer in ipairs(LAYERS) do
   local dbPath = string.format("%s/%s/regressiondb", resultsDir, layer)
   local f = io.open(dbPath, "r")
   if not f then
      print(string.format("WARNING: no regressiondb for layer '%s' at %s (skipped)", layer, dbPath))
   else
      f:close()
      local conn = sql.open(dbPath)
      local cols, ncols = conn:exec("pragma table_info(RegressionMeta)")
      local hasRunMode = false
      for i = 1, ncols do
         if cols.name[i] == "run_mode" then hasRunMode = true; break end
      end
      if not hasRunMode then
         error("Legacy regression database schema at " .. dbPath
            .. "; rerun runregression configure --drop-tables.")
      end
      local guid = conn:rowexec("select guid from RegressionMeta order by rowid desc limit 1")
      layerCounts[layer] = { passed = 0, acked = 0, failed = 0 }
      if guid then
         local t, nrow = conn:exec(string.format(
            "select name, status, runlog from RegressionData where guid=='%s'", guid))
         for i = 1, nrow do
            local status = tonumber(t.status[i])
            local key = t.name[i]
            -- The marker is emitted after comparison, never inferred from prose.
            local kind = (t.runlog[i] or ""):match("\nGKEYLL_COMPARISON_V1=([a-z_]+)\n$") or "unknown"
            table.insert(observations, {key = key, status = statusToString[status] or "unknown", kind = kind})
            if status == 1 then
               npass = npass + 1
               layerCounts[layer].passed = layerCounts[layer].passed + 1
            elseif BAD_STATUSES[status] then
               -- A new test has no baseline accepted output, which
               -- runregression records as a comparison failure. Ignore only
               -- that status; crashes, timeouts, compile failures, and no
               -- output remain CI failures even for candidate-only tests.
               if status == 0 and kind == "no_baseline" and isCandidateOnly(layer, key) then
                  table.insert(candidateOnly, key)
               elseif status == 0 and (kind == "numerical" or kind == "layout") and isAcked(layer, key) then
                  table.insert(ackedHits, key)
                  table.insert(ackedDetails, {key = key, kind = kind, detail = comparisonLines(t.runlog[i], 10)})
                  layerCounts[layer].acked = layerCounts[layer].acked + 1
               else
                  layerCounts[layer].failed = layerCounts[layer].failed + 1
                  table.insert(unacked, {
                     key = key, status = status == 0 and kind or (statusToString[status] or tostring(status)),
                     detail = comparisonLines(t.runlog[i], 10),
                  })
               end
            end
         end
      end
      conn:close()
   end
end

print(string.format(
   "Regression results: %d passed, %d candidate-only, %d acknowledged difference(s), %d unacknowledged failure(s)",
   npass, #candidateOnly, #ackedHits, #unacked))

if summaryFile then
   local summary, message = io.open(summaryFile, "w")
   if not summary then
      print(string.format("ERROR: cannot write regression summary %s: %s", summaryFile, message))
      os.exit(1)
   end
   summary:write(string.format(
      "c_regression_passed=%d\nc_regression_candidate_only=%d\nc_regression_acknowledged=%d\nc_regression_unacknowledged=%d\n",
      npass, #candidateOnly, #ackedHits, #unacked))
   -- One line per test so the GitHub report (ci/jenkins/github_report.py)
   -- can list failures without opening the SQLite database.
   for _, layer in ipairs(LAYERS) do
      local c = layerCounts[layer]
      if c then
         summary:write(string.format("c_regression_layer=%s:%d:%d:%d\n", layer, c.passed, c.acked, c.failed))
      end
   end
   for _, u in ipairs(unacked) do
      summary:write(string.format("c_regression_failure=%s:%s\n", u.key, u.status))
      for _, line in ipairs(u.detail) do
         summary:write(string.format("c_regression_failure_detail=%s|%s\n", u.key, line))
      end
   end
   for _, key in ipairs(ackedHits) do
      summary:write(string.format("c_regression_acknowledged_test=%s\n", key))
   end
   for _, item in ipairs(ackedDetails) do
      summary:write(string.format("c_regression_acknowledged_kind=%s|%s\n", item.key, item.kind))
      for _, line in ipairs(item.detail) do
         summary:write(string.format("c_regression_acknowledged_detail=%s|%s\n", item.key, line))
      end
   end
   for _, key in ipairs(candidateOnly) do
      summary:write(string.format("c_regression_candidate_only_test=%s\n", key))
   end
   for _, item in ipairs(observations) do
      summary:write(string.format("c_regression_observed=%s|%s|%s\n", item.key, item.status, item.kind))
   end
   summary:close()
end

if #ackedHits > 0 then
   print(string.format("Acknowledged (per %s):", tostring(ackFile)))
   for _, item in ipairs(ackedDetails) do
      print("  " .. item.key .. " [" .. item.kind .. "]")
      for _, line in ipairs(item.detail) do print("    " .. line) end
   end
end

if #candidateOnly > 0 then
   print("Candidate-only tests (executed but not compared to a baseline):")
   for _, key in ipairs(candidateOnly) do print("  " .. key) end
end

if #unacked > 0 then
   print("")
   print("UNACKNOWLEDGED FAILURES:")
   for _, u in ipairs(unacked) do
      print(string.format("  %s [%s]", u.key, u.status))
      for _, line in ipairs(u.detail) do print("      " .. line) end
   end
   print("")
   print("Only validated numerical or output layout differences may be acknowledged.")
   print("Supply a file with --ok2fail or publish a revision-matched GitHub acknowledgment.")
   os.exit(1)
end

os.exit(0)
