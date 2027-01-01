""" End-to-end reproducibility of a tree search.

The template-application tests in `tests/chem/test_reaction_determinism.py`
pin the ordering of a single application. This pins the property a user
actually cares about: that two whole searches return the same routes. The
absence of such a test is why documentation claiming reproducibility without
`search.random_seed` survived review once.

These need the downloaded public models and stock, so they skip when the data
is absent.
"""
import hashlib
import os
import pathlib
import subprocess
import sys

import pytest

# CI can point this at its own copy of the public data; otherwise these fall
# back to the local download, which is git-ignored and so absent on a fresh
# clone. When they skip, the ordering fix itself is still covered without any
# data by tests/chem/test_reaction_determinism.py -- what is lost here is the
# end-to-end check that a whole search reproduces, which is the gap that let a
# false reproducibility claim ship once already.
_CONFIG = pathlib.Path(
    os.environ.get(
        "AIZYNTHFINDER_TEST_CONFIG",
        pathlib.Path(__file__).parent.parent / "aizynth-data" / "config.yml",
    )
)

pytestmark = pytest.mark.skipif(
    not _CONFIG.exists(),
    reason=(
        f"needs the public data; set AIZYNTHFINDER_TEST_CONFIG or download to {_CONFIG}"
    ),
)

_SCRIPT = """
import hashlib, json
from aizynthfinder.aizynthfinder import AiZynthFinder
finder = AiZynthFinder(configfile={config!r})
{algorithm_line}
finder.stock.select("zinc")
finder.expansion_policy.select("uspto")
finder.filter_policy.select("uspto")
{seed_line}
finder.target_smiles = "Oc1ccccc1O"
finder.tree_search()
finder.build_routes()
blob = json.dumps([json.dumps(d, sort_keys=True) for d in finder.routes.dicts])
print(hashlib.sha256(blob.encode()).hexdigest())
"""


def _search_digest(hash_seed, seed=42, algorithm=None):
    seed_line = f"finder.config.search.random_seed = {seed}" if seed is not None else ""
    algorithm_line = (
        f"finder.config.search.algorithm = {algorithm!r}" if algorithm else ""
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _SCRIPT.format(
                config=str(_CONFIG),
                seed_line=seed_line,
                algorithm_line=algorithm_line,
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": hash_seed, "MPLBACKEND": "Agg"},
    )
    return proc.stdout.strip().splitlines()[-1]


def test_seeded_search_is_reproducible_across_hash_seeds():
    """With random_seed set, the hash seed must not change the routes."""
    digests = {seed: _search_digest(seed) for seed in ("0", "1", "12345")}

    assert len(set(digests.values())) == 1, f"routes varied by hash seed: {digests}"
    assert len(next(iter(digests.values()))) == 64


# The other search algorithms this package ships. breadth_first is left out:
# it explores exhaustively and takes minutes per run even with the limits
# lowered, which is too slow for a test. It was checked by hand under
# PYTHONHASHSEED 0, 1 and 7 with iteration_limit and max_transforms set to 3,
# and returned 24 routes with an identical digest each time.
_OTHER_ALGORITHMS = {
    "retrostar": "aizynthfinder.search.retrostar.search_tree.SearchTree",
    "dfpn": "aizynthfinder.search.dfpn.search_tree.SearchTree",
}


@pytest.mark.parametrize("algorithm", sorted(_OTHER_ALGORITHMS))
def test_other_algorithms_are_reproducible_across_hash_seeds(algorithm):
    """The guarantee is documented without naming an algorithm, so the
    non-default search algorithms have to honour it too. They share
    `_apply_with_rdchiral`, so the ordering fix should cover them, but that was
    an assumption until it was measured."""
    path = _OTHER_ALGORITHMS[algorithm]
    digests = {seed: _search_digest(seed, algorithm=path) for seed in ("0", "1")}

    assert (
        len(set(digests.values())) == 1
    ), f"{algorithm} routes varied by hash seed: {digests}"
