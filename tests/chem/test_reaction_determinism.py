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
import re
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
print("|".join(".".join(m.mapped_smiles for m in tup) for tup in rxn.reactants))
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
    the behaviour.

    Compares mapped_smiles, not smiles: two outcomes can share an unmapped
    SMILES and differ only in atom map numbering, so comparing the unmapped
    form would let a sort keyed on it pass while the molecule at a given index
    still varied.
    """
    mol = TreeMolecule(parent=None, smiles=CATECHOL)
    baseline = [
        ".".join(m.mapped_smiles for m in tup)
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
    _ = TemplatedRetroReaction(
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
            ".".join(m.mapped_smiles for m in tup)
            for tup in TemplatedRetroReaction(
                TreeMolecule(parent=None, smiles=CATECHOL),
                smarts=MULTI_OUTCOME_SMARTS,
            ).reactants
        ]
        assert (
            produced == baseline
        ), f"order changed for input permutation {permutation}"


AMIDE_SMARTS = "[C:1](=[O:2])-[NH;D2;+0:3]>>[C:1](=[O:2])-[OH].[NH2;D1;+0:3]"


def test_zero_outcome_template_returns_empty():
    """A template that matches nothing: sorting an empty list is a no-op.

    The template is exercised on a molecule it does match as well, so an empty
    result for catechol means "did not match" rather than "template is broken".
    An earlier version of this test used a malformed SMARTS that mapped two
    product atoms to :2, and so passed for the wrong reason.
    """
    productive = TemplatedRetroReaction(
        TreeMolecule(parent=None, smiles="CC(=O)Nc1ccccc1"), smarts=AMIDE_SMARTS
    )
    assert (
        productive.reactants
    ), "template must be productive for this test to mean anything"

    # Catechol has no nitrogen, so the same template cannot match it
    rxn = TemplatedRetroReaction(
        TreeMolecule(parent=None, smiles=CATECHOL), smarts=AMIDE_SMARTS
    )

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
    # Guard against passing because the path produced nothing at all
    assert results["0"]


def test_outcomes_are_ordered_by_the_full_mapped_string(mocker):
    """The sort key must be the whole outcome string, not a derived form.

    A key that ignores atom map numbers (for example the unmapped SMILES) leaves
    entries that tie under it in rdchiral's own order, which is the randomized
    order this change exists to remove. Python's sort is stable, so such a key
    silently reintroduces the bug.

    Asserting this through the produced molecules does not work: the catechol
    fixture's four outcomes collapse to two distinct mapped forms once
    `_update_unmapped_atom_num` renumbers them, so a map-insensitive key is
    invisible there. This pins the order handed to the molecule-building loop
    instead.
    """
    raw = [
        "[OH:1][c:2]1[cH:3][cH:4][c:5]([Br:9])[cH:6][c:7]1[OH:8]",
        "[OH:1][c:2]1[cH:3][cH:4][c:5]([Br:10])[cH:6][c:7]1[OH:8]",
        "[OH:1][c:2]1[cH:3][c:4]([Br:9])[cH:5][cH:6][c:7]1[OH:8]",
    ]
    shuffled = [raw[1], raw[2], raw[0]]
    # The fixture is only meaningful if the two candidate keys disagree: sorting
    # the whole string must differ from sorting with map numbers stripped.
    def stripped(template: str) -> str:
        return re.sub(r":\d+", "", template)

    assert sorted(shuffled) != sorted(shuffled, key=stripped)
    mocker.patch.object(reaction_module.rdc, "rdchiralRun", return_value=list(shuffled))

    seen = []
    real_tree_molecule = reaction_module.TreeMolecule

    def record(**kwargs):
        seen.append(kwargs["smiles"])
        return real_tree_molecule(**kwargs)

    mocker.patch.object(reaction_module, "TreeMolecule", side_effect=record)

    _ = TemplatedRetroReaction(
        real_tree_molecule(parent=None, smiles=CATECHOL), smarts=MULTI_OUTCOME_SMARTS
    ).reactants

    assert seen == sorted(shuffled)
