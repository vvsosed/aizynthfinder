""" Tests that template application returns its outcomes in a stable order.

rdchiral collects outcomes in ``final_outcomes = set()`` and returns
``list(final_outcomes)`` (rdchiral/main.py lines 131, 521, 531). That is a set
of SMILES *strings*, and CPython randomizes string hashing per process, so the
order varied between runs. ``RetroReaction.reactants[self.index]`` consumes that
order, so a permuted order selected a different reactant and the search returned
different routes.
"""
import itertools
import os
import subprocess
import sys

from aizynthfinder.chem import TreeMolecule
from aizynthfinder.chem import reaction as reaction_module
from aizynthfinder.chem.reaction import TemplatedRetroReaction

MULTI_OUTCOME_SMARTS = "[c:2]:[cH;D2;+0:1]:[c:3]>>Br-[c;H0;D3;+0:1](:[c:2]):[c:3]"
CATECHOL = "Oc1ccccc1O"

_SCRIPT = """
from aizynthfinder.chem import TreeMolecule
from aizynthfinder.chem.reaction import TemplatedRetroReaction
mol = TreeMolecule(parent=None, smiles={smiles!r})
rxn = TemplatedRetroReaction(mol, smarts={smarts!r}, use_rdchiral={use_rdchiral!r})
print("|".join(".".join(m.smiles for m in tup) for tup in rxn.reactants))
"""


def _outcomes_under_hash_seed(seed, use_rdchiral=True):
    """Run one template application in a fresh process with a given hash seed.

    A subprocess is required: PYTHONHASHSEED is read once at interpreter
    start-up, so setting it from inside a running process has no effect.
    """
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _SCRIPT.format(
                smiles=CATECHOL,
                smarts=MULTI_OUTCOME_SMARTS,
                use_rdchiral=use_rdchiral,
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": seed, "MPLBACKEND": "Agg"},
    )
    return proc.stdout.strip()


def test_outcome_order_does_not_depend_on_hash_seed():
    # Several seeds: a permutation can coincide for one pair by chance.
    results = {
        seed: _outcomes_under_hash_seed(seed) for seed in ("0", "1", "2", "12345")
    }

    assert len(set(results.values())) == 1, f"order varied by hash seed: {results}"
    # Guard against the test passing because nothing was produced
    assert len(results["0"].split("|")) == 4


def test_outcome_order_is_independent_of_rdchiral_output_order(mocker):
    """Permuting what rdchiral returns must not change what we produce.

    This is the guarantee, stated without reference to the sort key: whatever
    order rdchiral hands over, the reactants come back the same way. Asserting
    "sorted by mapped string" instead would pin the implementation rather than
    the behaviour, and the mapped strings are not visible from the public API
    (atom map numbers are rewritten when the TreeMolecule is built).
    """
    mol = TreeMolecule(parent=None, smiles=CATECHOL)
    baseline = [
        ".".join(m.smiles for m in tup)
        for tup in TemplatedRetroReaction(mol, smarts=MULTI_OUTCOME_SMARTS).reactants
    ]
    assert len(baseline) == 4

    captured = []
    real_run = reaction_module.rdc.rdchiralRun

    def capture(*args, **kwargs):
        out = real_run(*args, **kwargs)
        captured.append(list(out))
        return out

    mocker.patch.object(reaction_module.rdc, "rdchiralRun", side_effect=capture)
    TemplatedRetroReaction(
        TreeMolecule(parent=None, smiles=CATECHOL), smarts=MULTI_OUTCOME_SMARTS
    ).reactants
    raw = captured[0]
    assert len(raw) == 4

    for permutation in itertools.permutations(raw):
        if list(permutation) == raw:
            continue
        mocker.patch.object(
            reaction_module.rdc, "rdchiralRun", return_value=list(permutation)
        )
        produced = [
            ".".join(m.smiles for m in tup)
            for tup in TemplatedRetroReaction(
                TreeMolecule(parent=None, smiles=CATECHOL),
                smarts=MULTI_OUTCOME_SMARTS,
            ).reactants
        ]
        assert (
            produced == baseline
        ), f"order changed for input permutation {permutation}"


def test_zero_outcome_template_returns_empty():
    """A template that matches nothing: sorting an empty list is a no-op."""
    mol = TreeMolecule(parent=None, smiles=CATECHOL)
    # Catechol has no nitrogen, so this cannot match
    rxn = TemplatedRetroReaction(mol, smarts="[N:1]-[C:2]>>[N:1].[Cl;H0;D1;+0:2]-[C:2]")

    assert rxn.reactants == ()


def test_rdkit_path_order_is_stable_across_hash_seeds():
    """The use_rdchiral=False path: RDKit's C++ RunReactants, verified not assumed.

    The spec declines to change this path but requires its determinism be
    checked rather than taken on trust.
    """
    results = {
        seed: _outcomes_under_hash_seed(seed, use_rdchiral=False)
        for seed in ("0", "1", "2", "12345")
    }

    assert len(set(results.values())) == 1, f"rdkit path varied by hash seed: {results}"
