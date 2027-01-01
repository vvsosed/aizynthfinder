# Template application: caching and reproducibility

Date: 2027-01-01
Status: proposed

## Intent and why

Two defects in the same code path, `TemplatedRetroReaction._apply_with_rdchiral`
in `aizynthfinder/chem/reaction.py`.

**1. Setup work is repeated.** Every template application constructs a fresh
`rdchiralReaction` from the SMARTS and a fresh `_RdChiralProductWrapper` from the
molecule. Both are pure functions of their input, and rdchiral's own docstring
says `rdchiralReaction` exists "to pre-do a lot of work instead of doing it for
every mol-template pair"; `rdchiralRunText` warns its approach is "NOT
recommended for library application, since initialization is pretty slow".
Measured in one search: each template rebuilt 9-15x per distinct SMARTS, each
molecule wrapper 20-30x per distinct molecule.

**2. Runs are not reproducible.** `rdchiral` collects outcomes in
`final_outcomes = set()` and returns `list(final_outcomes)` (`rdchiral/main.py`
lines 131, 521, 531). That is a set of SMILES *strings*, and CPython randomizes
string hashing per process, so the order varies between runs.
`RetroReaction.reactants[self.index]` consumes that order, so a permuted order
selects a different reactant and the search returns different routes.

The `search.random_seed` option added in PR #4 does not fix this, and cannot:
it seeds `random` and `numpy.random`, while the order comes from string hashing,
and `PYTHONHASHSEED` can only be set before the interpreter starts. Its
documentation in `docs/configuration.rst` currently claims runs can be
reproduced, which is false as shipped.

## Goals

- Stop rebuilding per-application objects that depend only on their inputs.
- Make a search reproducible run to run on the same machine and inputs, with no
  environment variable required.
- Leave `docs/configuration.rst` saying something true about `random_seed`.

## Non-goals

- Making `rdchiralRun` itself faster, or patching/vendoring rdchiral.
- Upstream PRs to MolecularAI (decided: fork only; upstream is dormant since
  2026-04-13 with PRs #205 and #197 unanswered).
- Reproducibility across machines, RDKit versions, or rdchiral versions.
- Touching the `_apply_with_rdkit` path, whose ordering comes from RDKit's C++
  `RunReactants` and is believed deterministic. To be verified, not assumed; if
  it is not deterministic, that is a separate change.
- Anything to do with GPU inference.

## Anti-goals

These would make the change a failure even if it worked:

- Changing which reactants a template produces. The *set* of outcomes must be
  untouched; only their order may change.
- Unbounded memory growth. The USPTO library has 42,554 templates.
- A cached object that goes stale because the thing it describes was mutated.
- Reproducibility that holds only when `random_seed` is set. The order must not
  depend on the hash seed at all, whether or not a seed is configured.

## Constraints

- rdchiral is a third-party dependency and is not being modified. Reuse of
  `rdchiralReaction` is explicitly supported: `rdchiralRun` begins with
  `rxn.reset()` to undo template atom-map mutation from prior uses.
- Sorting necessarily changes today's arbitrary ordering, so saved routes from
  before this change will not reproduce byte-for-byte. Accepted by the user.
- `black` 22.12.0 must report the tree unchanged (it needs `--fast` on Python
  3.12; see its `ast.Str` crash).
- The suite must stay at 399 passed / 7 xfailed, and needs `MPLBACKEND=Agg`.

## Approaches

### Repeated setup

1. **Cache both the template and the wrapper. Chosen.** Measured 59.45s -> 39.42s
   over four targets (34%), per target 21-44%, with byte-identical routes and
   identical non-timing stats once `PYTHONHASHSEED` was pinned to remove the
   unrelated noise. Equivalence separately checked by replaying 1,200 real
   applications in shuffled order, templates reused up to 22x: 0 mismatches.
2. Cache only the template. Simpler, no object-lifetime question, but gives up
   the larger of the two savings (wrapper redundancy is 20-30x vs 9-15x).
3. Cache only the wrapper. Leaves repeated SMARTS parsing in place.
4. Memoize at the `_apply_with_rdchiral` level on (smarts, molecule). Rejected:
   it would cache the `TreeMolecule` results, which carry parent pointers and
   atom-map state, so entries could not be shared between nodes.

### Reproducibility

1. **Sort the outcomes, and document the guarantee. Chosen.** Deterministic on
   any machine with no environment variable. Cost: today's ordering changes.
2. Document `PYTHONHASHSEED=0` and change no code. Rejected by the user: the
   seed option stays half-useless and the default stays irreproducible.
3. Sort only when `random_seed` is set. Rejected: two code paths, and it would
   leave the default non-reproducible, which is anti-goal 4.
4. Patch rdchiral to preserve generation order. Rejected: the set destroys that
   order, so it cannot be recovered without forking the dependency.

## The design

In `aizynthfinder/chem/reaction.py`:

- A module-level `lru_cache` keyed on the SMARTS string returns the
  `rdchiralReaction`. Bounded, not `maxsize=None`, because of anti-goal 2.
  Exceptions are not cached by `lru_cache`, so an invalid template keeps raising
  exactly as it does now.
- The `_RdChiralProductWrapper` is cached on the `TreeMolecule` it describes, so
  its lifetime is the molecule's and nothing global grows. `Molecule` has no
  `__slots__`, so an attribute can be attached.
- The outcome list from `rdchiralRun` is sorted before being turned into
  `TreeMolecule` objects. The sort key is the mapped outcome string rdchiral
  returns, which is a total order over the entries: the entries are distinct
  (they come from a set) and carry atom map numbers, so two entries that reduce
  to the same unmapped SMILES still order deterministically.

In the docs:

- `docs/configuration.rst`: `random_seed` no longer claims to make a run
  reproducible on its own; state what it actually seeds, and that outcome
  ordering is what made runs diverge.
- A note on the reproducibility guarantee and its limits (same machine, same
  RDKit and rdchiral versions).
- `CHANGELOG.md`: both changes, with the measured figure and the fact that
  route ordering changes.

## Verification

- Red-green for each change: remove the fix, watch the specific test fail,
  restore.
- A test that two searches in *separate processes with different*
  `PYTHONHASHSEED` values produce identical routes. This is the regression test
  for defect 2 and must fail on today's code.
- A test that the cached template and wrapper are reused rather than rebuilt,
  and that `rdchiralRun` still receives an equivalent object.
- Equivalence: routes and non-timing stats for the four benchmark targets,
  before and after the caching change, with ordering already made deterministic.
- Benchmark re-run to confirm the speed-up survives alongside the sort.
- Full suite, and `black --fast --check`.

## Left to the builder

- The `lru_cache` bound. Large enough that a single search never evicts
  (observed ~350 distinct templates per search), small enough to bound memory.
- Whether the determinism regression test spawns subprocesses via
  `subprocess.run` with a modified environment, or is marked and skipped when
  that is impractical. It must genuinely vary `PYTHONHASHSEED`, since setting it
  in-process has no effect.
- Whether the ordering guarantee is documented in `configuration.rst`, a new
  page, or both.
