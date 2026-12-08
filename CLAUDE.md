# EcoLibrium

Ship force-equilibrium / performance prediction tool (Python). Sources in `src/`, test cases in `data/testcases/`.
`setup.py` creates the `PPPenv` venv and installs `requirements.txt`.

## Repository

- Remote: https://github.com/JLHARREN/EcoLibrium (branch `main`)
- `doc/` is **not** uploaded — excluded via `.gitignore` (also `PPPenv/`, `__pycache__/`, `.pytest_cache/`).
- `gh` CLI is not installed on this machine; use plain `git` (Git Credential Manager handles auth).

## Workflow

- Commit automatically once a change builds and `python -m pytest -q` (in `src/`) passes.

## Progress log

- 2026-12-07: `git init -b main`, added `.gitignore` and this file, initial commit of `src/`, `data/`,
  `setup.py`, `startJL.py`, `requirements.txt`; remote `origin` set and pushed to `main`.
  If the push did not complete, resume with: `git push -u origin main`.
- 2026-12-07: Code review of `src/` done (no code changed yet). State found:
  - `ppp.py` is the working entry point; `main.py` is stale (old `findEquilibrium` signature).
  - pytest: 44 pass, 12 fail (force-module tests use the old constructor without `cfgpath`).
  - Neither test case runs as-is: `swopp` uses `flettnerForcesFromFile3` (doesn't exist), wide-format
    efficiency files (code expects long `eps k fD fL onoff`), and has no `phi` in `<stateVector>`;
    `mo5375_3DoF` uses the wave module, which fails to load.
  - Wave/Pod/Keel/Ice modules lack the `cfgpath` constructor argument; Pod/Keel/Ice never call `calcM()`.
  - Main bugs: Flettner `fL` uses `fDinterp`; output is written before AWA/AWS are set (CSV shows 0);
    `messages.error(defer_stop=True)` lacks `global` so it never stops the run.
  - Next step: user to decide which fixes to apply.
- 2026-12-07: Review items 1–8 fixed (commit 240fd3b, not pushed yet):
  - `equi.py`: `MinPower.evaluate()` computes forces once per state vector (cached) for objective and
    constraint; after the optimizer, re-evaluates at `res.x` and copies AWA/AWS into env before writing.
    "Number of force evaluations" now counts real evaluations (higher than before, same results).
  - Flettner `fL` uses `fLinterp`; efficiency file may be long or wide (eps × k matrix) format.
  - Waves/Pod/Keel/Ice: take `cfgpath`, join file paths, call `calcM()`. Waves: speed interpolation
    rewritten (file speeds in kn). `rudderFromEqn` stops with a clear error (not implemented).
  - `messages.error` uses `global error_flag`. `waves.py`: `np.float` → `float`, trapz/trapezoid shim.
  - `main.py` is a wrapper for `ppp.main()`; `svnversion` replaced by `git describe` → `version.txt`.
  - `swopp/cfg_with2.xml` runs (module name fixed, `phi` added). `mo5375_3DoF` still outdated
    (old headers, rotor by `rpm` not `k`, no RPM limits/PD_kW) — needs real values from the user.
  - Tests: 54 pass; 2 fail on reference values from old code (wind −339962 vs −346453 N;
    propeller test passes rpm already converted to rps, so it's converted twice) — user to decide.
  - `startJL.py` removed (user confirmed it is no longer needed).
  - Open from review (not done): items 9–12 (module order, Flettner k mutation, righting-moment Fz,
    Kramer deg/rad) and the smaller issues list.
- 2026-12-07: `requirements.txt` updated to the versions tested here (Python 3.13): numpy 2.2.1, scipy 1.15.1,
  pandas 2.2.3, matplotlib 3.10.0, progressbar2 4.5.0, pytest 9.0.3. Dropped unused imageio and jupyterlab.
  Verified in a fresh venv: installs cleanly, same test results, swopp case gives the same solution.
- 2026-12-07: Svenja DP case started (`data/testcases/svenja/`, untracked; PDF is KONGSBERG PROPRIETARY —
  don't commit it until the user decides). Report = StatCap DP capability (6 thrusters, 0 kn, 1–2 kn current).
  - Uthlande run: `C:\Users\jan.lassen\programs\Uthlande\uthlande-database\SAL\12-0001_svenja_AZP`
    (RAOs in `stripData/rao/RAO/raoDriftForces.dat`, copied to the svenja folder; Uthlande's own
    station-keeping results in `manoeuvData/stationKeepingResults/{Vc2kn,Vc15kn,spec_20kn}`).
  - Wave reader generalised (commit d714927): header-driven, `<roll_amplitude_deg>` selects the data set.
  - Sanity check vs report case 1: surge matches at beam/quartering seas, sway ~2.5× lower than Kongsberg.
  - Open: scope (utilisation check vs. full envelope), load sources, git handling of the PDF; EcoLibrium
    still lacks tunnel/azimuth thruster modules, current loads and a limiting-weather search.
  - Known issue (not fixed): wave integration counts both 0° and 360° headings.
- 2026-12-07: Svenja DP case notes are kept in `data/testcases/svenja/NOTES.md` (folder is git-ignored;
  user: never commit the Svenja case).
- 2026-12-07: DP capability envelope added (commit f4cf73e): `tunnelThruster`, `azimuthThruster`,
  `currentForcesFromFile`, `dynamicAllowanceFromFile`, `core/envelope.py` with `<envelope run="yes">`
  config section (see docstring of `read_envelope` in `inout/readconfig.py`). Tests: 65 pass, the same
  2 old reference-value failures. Svenja case 1 setup and next steps: `data/testcases/svenja/NOTES.md`.
- 2026-12-07: Zero-wind NaN fixed (commit be8bf21): AWA via arctan2, JONSWAP returns zeros for Hs = 0.
  Svenja case 1 at 90 deg: limiting wind 28.0 kn (report 19.0 kn). Full case 1 envelope still to be rerun.
- 2026-12-07: Envelope thrust allocation by LP (`core/allocation_lp.py`, `<optimizer>lp|local|de</optimizer>`,
  default lp): global feasibility, DE/local search missed allocations (135 deg: 31.8-40.6 kn). Environmental
  loads cached per wind speed. Svenja case 1 full envelope (36 dirs) runs in 15 s. Tests: 71 pass, same 2 old failures.
  Next: polar comparison with the report's case 1, then cases 2-12.
- 2026-12-07: Lone DP case (Svenja's sister, `data/testcases/lone/`, git-ignored like Svenja; notes in its
  NOTES.md). New: `waveDriftFromTable` module (drift per Hs^2 over direction and Tp), azimuthThruster
  reverse thrust along `reverse_direction_deg` (propeller + rudder) incl. LP piece. Intact cases 1 and 13
  rebuilt with the report's own loads (match printouts within 0.9 tf): EcoLibrium +1.2 / +1.8 kn above
  StatCap on average, because StatCap's allocation leaves capacity unused. Tests: 74 pass, same 2 old failures.
- 2026-12-07: `currentDragElement` module (drag of a submerged element, e.g. tidal turbine) and envelope options
  `<wave_direction_deg>` / `<current_direction_deg>` (fixed directions while the wind rotates). Lone turbine
  variant (local): see `data/testcases/lone/NOTES.md`. Tests: 76 pass, same 2 old failures.
- 2026-12-08: Envelope output: plot title gives the case name and failed thrusters (`<case_name>`, `<failed>`
  in the envelope section, default name = config file), title no longer overlaps the 0 deg label;
  every envelope run also writes `topview_all.pdf` (`core/topview.py`, moved from the lone case script).
  Lone heading 0/-15/+15 failure modes (report cases 14-24) and worst-case plots: `data/testcases/lone/NOTES.md`.
