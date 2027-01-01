# Template application: caching and reproducibility — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make template application reproducible run-to-run and stop it rebuilding rdchiral objects that depend only on their inputs.

**Architecture:** Three changes to `TemplatedRetroReaction._apply_with_rdchiral` in `aizynthfinder/chem/reaction.py`: sort the outcome list rdchiral returns, memoise the parsed template on its SMARTS with a bounded `lru_cache`, and cache the product wrapper on the `TreeMolecule` it describes. The sort lands first so the caching changes can be checked for output equivalence against a stable baseline.

**Tech Stack:** Python 3.12, rdchiral (pure-Python build, `RDCHIRAL_CPP = False` here), RDKit, pytest 6.2.5, black 22.12.0.

**Spec:** `docs/superpowers/specs/2027-01-01-rdchiral-caching-and-determinism-design.md`

## Global Constraints

- The *set* of outcomes a template produces must not change. Only their order may.
- The template cache must be bounded, not `maxsize=None`. The USPTO library has 42,554 templates; a search touches ~350.
- Reproducibility must not depend on `search.random_seed` being set, nor on any environment variable.
- `pytest` needs `-p no:anyio`; the full suite needs `MPLBACKEND=Agg` and must stay at 399 passed / 7 xfailed (plus the tests added here).
- `black --fast --check .` must report no changes (plain `black` crashes on Python 3.12 with `module 'ast' has no attribute 'Str'`).
- Upstream PRs are out of scope. Fork only.

## Review Focus

Input classes the spec implies but no task above would otherwise exercise. Each has its test assigned to the task that owns the code.

1. **An invalid SMARTS that makes `rdchiralReaction` raise.** `lru_cache` does not cache exceptions, so the error must still surface on *every* call, not just the first. Test in Task 2.
2. **The `RDCHIRAL_CPP = True` branch**, where `_RdChiralProductWrapper` is rebound to a function returning `rdc.rdchiralReactants(mol.mapped_smiles)`. Not exercised on this machine, and the wrapper cache must still work there. Test in Task 3.
3. **A template that yields zero outcomes.** Sorting an empty list must be a no-op, not an error. Test in Task 1.
4. **A molecule reused across many templates after sanitisation.** The cached wrapper must not go stale. `Molecule.sanitize` is idempotent (`if self._is_sanitized: return`), which is what makes this safe; pin it. Test in Task 3.
5. **The `use_rdchiral=False` path.** The spec declines to change it but requires its determinism be verified, not assumed. Test in Task 1.

## File Structure

- **Modify** `aizynthfinder/chem/reaction.py` — all three production changes. Add `lru_cache` to the existing `from functools import partial` import.
- **Create** `tests/chem/test_reaction_determinism.py` — outcome ordering, including the cross-process hash-seed regression test.
- **Create** `tests/chem/test_reaction_caching.py` — cache reuse, bounding, and exception behaviour.
- **Modify** `docs/configuration.rst` — the false `random_seed` claim at line 145 and the YAML comment at line 52.
- **Modify** `CHANGELOG.md` — both changes under `## Unreleased`.

**Shared test fixture** (verified to give 4 outcomes over 2 distinct molecules, needs no model files):

```python
MULTI_OUTCOME_SMARTS = "[c:2]:[cH;D2;+0:1]:[c:3]>>Br-[c;H0;D3;+0:1](:[c:2]):[c:3]"
CATECHOL = "Oc1ccccc1O"   # -> {"Oc1ccc(Br)cc1O", "Oc1cccc(Br)c1O"}
```

---

### Task 1: Deterministic outcome ordering

**Files:**
- Modify: `aizynthfinder/chem/reaction.py` — `_apply_with_rdchiral`, the loop over `reactants` (~line 343)
- Test: `tests/chem/test_reaction_determinism.py` (create)

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: the guarantee that `TemplatedRetroReaction.reactants` is ordered by rdchiral's mapped outcome string. Tasks 2 and 3 rely on this to compare output before/after caching.

- [ ] **Step 1: Write the cross-process regression test**

This is the test that must fail on current code. It varies `PYTHONHASHSEED`, which has no effect when set in-process, so it must spawn subprocesses.

```python
import os
import subprocess
import sys

MULTI_OUTCOME_SMARTS = "[c:2]:[cH;D2;+0:1]:[c:3]>>Br-[c;H0;D3;+0:1](:[c:2]):[c:3]"
CATECHOL = "Oc1ccccc1O"

_SCRIPT = """
from aizynthfinder.chem import TreeMolecule
from aizynthfinder.chem.reaction import TemplatedRetroReaction
mol = TreeMolecule(parent=None, smiles={smiles!r})
rxn = TemplatedRetroReaction(mol, smarts={smarts!r})
print("|".join(".".join(m.smiles for m in tup) for tup in rxn.reactants))
"""


def _outcomes_under_hash_seed(seed):
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT.format(smiles=CATECHOL, smarts=MULTI_OUTCOME_SMARTS)],
        capture_output=True, text=True, check=True,
        env={**os.environ, "PYTHONHASHSEED": seed, "MPLBACKEND": "Agg"},
    )
    return proc.stdout.strip()


def test_outcome_order_does_not_depend_on_hash_seed():
    # Several seeds: a permutation can coincide for one pair by chance.
    results = {seed: _outcomes_under_hash_seed(seed) for seed in ("0", "1", "2", "12345")}

    assert len(set(results.values())) == 1, f"order varied by hash seed: {results}"
    # Guard against the test passing because nothing was produced
    assert len(results["0"].split("|")) == 4
```

- [ ] **Step 2: Run it and confirm it fails for the right reason**

Run: `MPLBACKEND=Agg python -m pytest tests/chem/test_reaction_determinism.py -v -p no:anyio`
Expected: FAIL on the `order varied by hash seed` assertion, with the four seeds showing at least two distinct orderings. A failure mentioning a missing import or a subprocess error is a broken test, not a reproduced bug — fix the test and re-run until it fails on that assertion.

- [ ] **Step 3: Write the remaining ordering tests**

Three tests, in the same file:
- `test_outcomes_are_sorted_by_mapped_string` — applies `MULTI_OUTCOME_SMARTS` to `CATECHOL` and asserts the returned order equals the order sorted by the mapped outcome string.
- `test_zero_outcome_template_returns_empty` (Review Focus 3) — a SMARTS that matches nothing returns `()`, no exception.
- `test_rdkit_path_order_is_stable_across_hash_seeds` (Review Focus 5) — the same cross-process check with `use_rdchiral=False`. If it passes before any change, record that in the test's docstring as the verification the spec asked for; if it fails, stop and report rather than widening the change.

- [ ] **Step 4: Sort the outcomes in `_apply_with_rdchiral`**

Sort the `reactants` list returned by `rdc.rdchiralRun` before the `for reactant_str in reactants:` loop. Sort the mapped strings themselves — they are distinct, since they come from rdchiral's set, and carry atom map numbers, so entries reducing to the same unmapped SMILES still order deterministically. Add a comment naming `rdchiral/main.py`'s `return list(final_outcomes)` as the reason.

- [ ] **Step 5: Run the new tests and the suite**

Run: `MPLBACKEND=Agg python -m pytest tests/chem/ -p no:anyio -q`
Expected: all pass.
Then: `MPLBACKEND=Agg python -m pytest tests/ -p no:anyio -q` — 399 passed plus the new tests, 7 xfailed, 0 failed. Any pre-existing test that asserts a specific reactant order will fail here; that is a real consequence of the change, so update the expectation and say so in the commit, do not weaken the assertion.

- [ ] **Step 6: Verify red-green by reverting**

Comment out the sort, confirm `test_outcome_order_does_not_depend_on_hash_seed` fails, restore it, confirm it passes.

- [ ] **Step 7: Commit**

```bash
git add aizynthfinder/chem/reaction.py tests/chem/test_reaction_determinism.py
git commit -m "Order template outcomes deterministically"
```

---

### Task 2: Cache the parsed template

**Files:**
- Modify: `aizynthfinder/chem/reaction.py` — import line 7, new module-level function, `_apply_with_rdchiral`
- Test: `tests/chem/test_reaction_caching.py` (create)

**Interfaces:**
- Consumes: Task 1's ordering guarantee.
- Produces: `_cached_rdchiral_reaction(smarts: str)` at module level, wrapped in `functools.lru_cache`, so tests can call `.cache_clear()` and `.cache_info()`.

- [ ] **Step 1: Write the failing tests**

```python
def test_same_smarts_reuses_one_parsed_template():
    reaction._cached_rdchiral_reaction.cache_clear()
    first = reaction._cached_rdchiral_reaction(MULTI_OUTCOME_SMARTS)
    second = reaction._cached_rdchiral_reaction(MULTI_OUTCOME_SMARTS)
    assert first is second


def test_distinct_smarts_get_distinct_templates():
    ...  # two different SMARTS -> `is not`


def test_cache_is_bounded():
    # 42,554 templates exist; an unbounded cache is an anti-goal
    assert reaction._cached_rdchiral_reaction.cache_info().maxsize is not None


def test_invalid_smarts_raises_every_time():
    # Review Focus 1: lru_cache does not cache exceptions
    reaction._cached_rdchiral_reaction.cache_clear()
    for _ in range(2):
        with pytest.raises(Exception):
            reaction._cached_rdchiral_reaction("not a valid smarts")
```

An autouse fixture must call `_cached_rdchiral_reaction.cache_clear()` before and after each test, so cache state cannot leak between tests.

- [ ] **Step 2: Run to verify they fail**

Run: `MPLBACKEND=Agg python -m pytest tests/chem/test_reaction_caching.py -v -p no:anyio`
Expected: FAIL with `AttributeError: module ... has no attribute '_cached_rdchiral_reaction'`.

- [ ] **Step 3: Implement `_cached_rdchiral_reaction(smarts: str)` in `aizynthfinder/chem/reaction.py`**

Module-level, decorated with `lru_cache(maxsize=...)` — pick a bound that comfortably exceeds the ~350 distinct templates one search touches while staying far below 42,554. Add `lru_cache` to the `from functools import partial` import. Call it from `_apply_with_rdchiral` in place of `rdc.rdchiralReaction(self.smarts)`. Note in the docstring that reuse is safe because `rdchiralRun` begins with `rxn.reset()`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `MPLBACKEND=Agg python -m pytest tests/chem/ -p no:anyio -q` — all pass.

- [ ] **Step 5: Verify red-green**

Point `_apply_with_rdchiral` back at `rdc.rdchiralReaction(self.smarts)`, confirm no caching test fails (they test the helper directly) but that a test asserting `_apply_with_rdchiral` *uses* the helper does fail — if no such test exists, add one that patches `_cached_rdchiral_reaction` and asserts it was called. Restore.

- [ ] **Step 6: Commit**

```bash
git add aizynthfinder/chem/reaction.py tests/chem/test_reaction_caching.py
git commit -m "Cache the parsed rdchiral template per SMARTS"
```

---

### Task 3: Cache the product wrapper on the molecule

**Files:**
- Modify: `aizynthfinder/chem/reaction.py` — new module-level function, `_apply_with_rdchiral`
- Test: `tests/chem/test_reaction_caching.py` (extend)

**Interfaces:**
- Consumes: Task 2's `_cached_rdchiral_reaction`.
- Produces: `_cached_product_wrapper(mol: TreeMolecule)`, which stores the wrapper on an attribute of `mol`.

- [ ] **Step 1: Write the failing tests**

- `test_repeated_applications_reuse_one_wrapper` — two `TemplatedRetroReaction`s with different SMARTS on the *same* molecule yield the same wrapper object (patch or spy on `_RdChiralProductWrapper` and assert it was constructed once).
- `test_distinct_molecules_get_distinct_wrappers`.
- `test_wrapper_survives_repeated_sanitize` (Review Focus 4) — call `mol.sanitize()` between two applications; the cached wrapper is still used and the outcomes are unchanged. Assert `Molecule.sanitize` is idempotent rather than assuming it.
- `test_wrapper_cache_works_when_rdchiral_cpp` (Review Focus 2) — monkeypatch `reaction._RdChiralProductWrapper` to a stand-in mimicking the `RDCHIRAL_CPP` rebinding (a plain function, not a class) and assert caching still returns one object. This covers the branch this machine cannot run.

- [ ] **Step 2: Run to verify they fail**

Expected: FAIL with `AttributeError: ... '_cached_product_wrapper'`.

- [ ] **Step 3: Implement `_cached_product_wrapper(mol: TreeMolecule)`**

Look up a private attribute on `mol`; build and store `_RdChiralProductWrapper(mol)` on miss. `Molecule` has no `__slots__`, so attaching an attribute is fine. Reference `_RdChiralProductWrapper` by module global at call time, so the `RDCHIRAL_CPP` rebinding at the bottom of the file is still honoured. Call it from `_apply_with_rdchiral`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `MPLBACKEND=Agg python -m pytest tests/ -p no:anyio -q` — full suite green.

- [ ] **Step 5: Verify red-green for both caches**

Revert each cache in turn, confirm the specific test fails, restore.

- [ ] **Step 6: Verify output equivalence and measure**

With ordering now deterministic (Task 1), run the four benchmark targets with the caches in place and with both helpers bypassed, comparing routes and non-timing search stats. Expect identical output and a materially shorter runtime; the spike measured 59.45s -> 39.42s. Record the figures actually observed — do not reuse the spike's numbers. Also record solved-rate per target, so the ordering change can be shown not to have degraded search quality. If output differs, stop and report; do not adjust the comparison to pass.

- [ ] **Step 7: Commit**

```bash
git add aizynthfinder/chem/reaction.py tests/chem/test_reaction_caching.py
git commit -m "Cache the rdchiral product wrapper per molecule"
```

---

### Task 4: Correct the documentation

**Files:**
- Modify: `docs/configuration.rst` — line 145 table row, line 52 YAML comment
- Modify: `CHANGELOG.md` — `## Unreleased`

**Interfaces:**
- Consumes: the measured figures from Task 3 Step 6.

- [ ] **Step 1: Correct the `random_seed` description**

Line 145 currently says the seed "makes a run reproducible". It does not: ordering, not RNG draws, was what made runs diverge. State what it actually seeds (`random` and `numpy.random`, for tie-breaking within the search), and drop the reproducibility claim from it.

- [ ] **Step 2: Document the reproducibility guarantee**

State that two searches on the same machine, inputs and versions now return the same routes, that this no longer requires `PYTHONHASHSEED`, and its limits: same machine, same RDKit and rdchiral versions. Mention that route *ordering* changed with this release, so routes saved earlier will not reproduce byte-for-byte.

- [ ] **Step 3: Update `CHANGELOG.md`**

Two entries under `## Unreleased`: the determinism fix (a bugfix, noting the behaviour change) and the caching speed-up (with the measured figure from Task 3, not the spike's).

- [ ] **Step 4: Verify the docs build and formatting**

`docs/` has no sphinx in `.venv`; parse the changed file with docutils in a throwaway environment:
`uv run --quiet --isolated --with docutils --no-project python -c "..."`
Then: `black --fast --check .` — no changes.

- [ ] **Step 5: Commit**

```bash
git add docs/configuration.rst CHANGELOG.md
git commit -m "Correct the random_seed reproducibility claim"
```
