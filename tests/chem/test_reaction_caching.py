""" Tests for the caching of rdchiral objects used by template application.

Both objects cached here are pure functions of their input, and rdchiral is
built for their reuse: `rdchiralReaction`'s docstring says it exists "to pre-do
a lot of work instead of doing it for every mol-template pair", and
`rdchiralRun` opens with `rxn.reset()` to undo template atom-map mutation from
prior uses.
"""
import pytest

from aizynthfinder.chem import TreeMolecule
from aizynthfinder.chem import reaction as reaction_module
from aizynthfinder.chem.reaction import TemplatedRetroReaction

MULTI_OUTCOME_SMARTS = "[c:2]:[cH;D2;+0:1]:[c:3]>>Br-[c;H0;D3;+0:1](:[c:2]):[c:3]"
OTHER_SMARTS = "[c:2]:[cH;D2;+0:1]:[c:3]>>O-[c;H0;D3;+0:1](:[c:2]):[c:3]"
CATECHOL = "Oc1ccccc1O"


@pytest.fixture(autouse=True)
def clear_template_cache():
    """Cache state must not leak between tests in either direction."""
    reaction_module._cached_rdchiral_reaction.cache_clear()
    yield
    reaction_module._cached_rdchiral_reaction.cache_clear()


def test_same_smarts_reuses_one_parsed_template():
    first = reaction_module._cached_rdchiral_reaction(MULTI_OUTCOME_SMARTS)
    second = reaction_module._cached_rdchiral_reaction(MULTI_OUTCOME_SMARTS)

    assert first is second


def test_distinct_smarts_get_distinct_templates():
    first = reaction_module._cached_rdchiral_reaction(MULTI_OUTCOME_SMARTS)
    second = reaction_module._cached_rdchiral_reaction(OTHER_SMARTS)

    assert first is not second


def test_cache_is_bounded():
    # The USPTO library has 42,554 templates; an unbounded cache is an anti-goal
    maxsize = reaction_module._cached_rdchiral_reaction.cache_info().maxsize

    assert maxsize is not None
    # Comfortably above the ~350 distinct templates one search touches
    assert maxsize >= 1000


def test_invalid_smarts_raises_every_time():
    """Review Focus 1: lru_cache does not cache exceptions, so the error must
    surface on every call and not only the first."""
    for _ in range(2):
        with pytest.raises(Exception):
            reaction_module._cached_rdchiral_reaction("this is not a smarts")

    assert reaction_module._cached_rdchiral_reaction.cache_info().currsize == 0


def test_apply_uses_the_cached_template(mocker):
    """The production path must go through the cache, not around it."""
    spy = mocker.spy(reaction_module, "_cached_rdchiral_reaction")
    mol = TreeMolecule(parent=None, smiles=CATECHOL)

    TemplatedRetroReaction(mol, smarts=MULTI_OUTCOME_SMARTS).reactants

    spy.assert_called_once_with(MULTI_OUTCOME_SMARTS)


def test_repeated_applications_parse_the_template_once(mocker):
    real = mocker.spy(reaction_module.rdc, "rdchiralReaction")

    for _ in range(3):
        TemplatedRetroReaction(
            TreeMolecule(parent=None, smiles=CATECHOL), smarts=MULTI_OUTCOME_SMARTS
        ).reactants

    assert real.call_count == 1
