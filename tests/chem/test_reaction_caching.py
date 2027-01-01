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


def test_repeated_applications_reuse_one_wrapper(mocker):
    """One molecule, many templates: the wrapper is built once."""
    spy = mocker.spy(reaction_module, "_RdChiralProductWrapper")
    mol = TreeMolecule(parent=None, smiles=CATECHOL)

    for smarts in (MULTI_OUTCOME_SMARTS, OTHER_SMARTS):
        TemplatedRetroReaction(mol, smarts=smarts).reactants

    assert spy.call_count == 1


def test_distinct_molecules_get_distinct_wrappers():
    first = TreeMolecule(parent=None, smiles=CATECHOL)
    second = TreeMolecule(parent=None, smiles="Oc1ccccc1")

    assert reaction_module._cached_product_wrapper(
        first
    ) is not reaction_module._cached_product_wrapper(second)


def test_wrapper_cache_returns_one_object_per_molecule():
    mol = TreeMolecule(parent=None, smiles=CATECHOL)

    assert reaction_module._cached_product_wrapper(
        mol
    ) is reaction_module._cached_product_wrapper(mol)


def test_wrapper_survives_repeated_sanitize(mocker):
    """Review Focus 4: the cached wrapper must not go stale.

    What makes this safe is that `Molecule.sanitize` is idempotent, so a later
    call cannot change the molecule the wrapper already describes. That is
    asserted here rather than assumed.
    """
    mol = TreeMolecule(parent=None, smiles=CATECHOL)
    before = [
        ".".join(m.smiles for m in tup)
        for tup in TemplatedRetroReaction(mol, smarts=MULTI_OUTCOME_SMARTS).reactants
    ]

    # Idempotence of sanitize is the precondition for caching the wrapper
    assert mol._is_sanitized
    mapped_before = mol.mapped_smiles
    mol.sanitize()
    assert mol.mapped_smiles == mapped_before

    spy = mocker.spy(reaction_module, "_RdChiralProductWrapper")
    after = [
        ".".join(m.smiles for m in tup)
        for tup in TemplatedRetroReaction(mol, smarts=MULTI_OUTCOME_SMARTS).reactants
    ]

    assert after == before
    assert spy.call_count == 0, "wrapper was rebuilt after sanitize()"


def test_wrapper_cache_works_when_rdchiral_cpp(monkeypatch):
    """Review Focus 2: the RDCHIRAL_CPP branch rebinds _RdChiralProductWrapper
    to a plain function, which this machine does not exercise (RDCHIRAL_CPP is
    False here). The cache must hold an object either way."""
    built = []

    def fake_wrapper(mol):
        built.append(mol)
        return ("cpp-wrapper", mol.smiles)

    monkeypatch.setattr(reaction_module, "_RdChiralProductWrapper", fake_wrapper)
    mol = TreeMolecule(parent=None, smiles=CATECHOL)

    first = reaction_module._cached_product_wrapper(mol)
    second = reaction_module._cached_product_wrapper(mol)

    assert first is second
    assert len(built) == 1


def test_apply_uses_the_cached_wrapper(mocker):
    spy = mocker.spy(reaction_module, "_cached_product_wrapper")
    mol = TreeMolecule(parent=None, smiles=CATECHOL)

    TemplatedRetroReaction(mol, smarts=MULTI_OUTCOME_SMARTS).reactants

    spy.assert_called_once_with(mol)
