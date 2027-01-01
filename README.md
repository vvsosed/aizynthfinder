# AiZynthFinder

[![License](https://img.shields.io/github/license/MolecularAI/aizynthfinder)](https://github.com/MolecularAI/aizynthfinder/blob/master/LICENSE)
[![Tests](https://github.com/MolecularAI/aizynthfinder/workflows/tests/badge.svg)](https://github.com/MolecularAI/aizynthfinder/actions?workflow=tests)
[![codecov](https://codecov.io/gh/MolecularAI/aizynthfinder/branch/master/graph/badge.svg)](https://codecov.io/gh/MolecularAI/aizynthfinder)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/python/black)
[![version](https://img.shields.io/github/v/release/MolecularAI/aizynthfinder)](https://github.com/MolecularAI/aizynthfinder/releases)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MolecularAI/aizynthfinder/blob/master/contrib/notebook.ipynb)

AiZynthFinder is a tool for retrosynthetic planning. The default algorithm is based on a Monte Carlo tree search that recursively breaks down a molecule to purchasable precursors. The tree search is guided by a policy that suggests possible precursors by utilizing a neural network trained on a library of known reaction templates. This setup is completely customizable as the tool
supports multiple search algorithms and expansion policies.

An introduction video can be found here: [https://youtu.be/r9Dsxm-mcgA](https://youtu.be/r9Dsxm-mcgA)

## Prerequisites

Before you begin, ensure you have met the following requirements:

* Linux, Windows or macOS platforms are supported - as long as the dependencies are supported on these platforms.

* You have a python 3.10 - 3.12 environment. Any environment manager will do - `venv`, [uv](https://docs.astral.sh/uv/), [pyenv](https://github.com/pyenv/pyenv) or [conda](https://docs.conda.io/en/latest/miniconda.html). Conda is not a requirement.

* Enough memory and disk. The public ZINC stock contains 17.4 million compounds and is held in memory for the duration of a search, so a single target peaks at roughly **5.5 GB of RAM**. 16 GB of RAM is a comfortable minimum; 8 GB will swap. The public data files need about **800 MB** of disk, and an `[all]` installation roughly **6 GB** more.

The tool has been developed on a Linux platform, but the software is also used on Windows and macOS.

## Installation

### For end-users

First create and activate a python 3.10 - 3.12 environment, for instance with `venv`

    python3.12 -m venv aizynth-env       # on Windows: py -3.12 -m venv aizynth-env
    source aizynth-env/bin/activate      # on Windows: aizynth-env\Scripts\activate

or, if you prefer conda

    conda create -n aizynth-env "python>=3.10,<3.13"
    conda activate aizynth-env

Name the interpreter explicitly, as in the `venv` example above. A bare
`python -m venv` picks up whatever `python` happens to be, and a 3.13 or newer
interpreter fails only later, with an opaque
`Could not find a version that satisfies the requirement aizynthfinder` from pip.

Then install the package from pypi

    python -m pip install "aizynthfinder[all]"

for a smaller package, without all the functionality, you can also type

    python -m pip install aizynthfinder

Keep the quotes around `"aizynthfinder[all]"`. Shells that expand square brackets as
a glob pattern - zsh, the default shell on macOS - otherwise fail with
`no matches found: aizynthfinder[all]`.

> **Known packaging issue in released versions.** `aizynthfinder` requires `numpy<2`,
> while `pyarrow` - reached through `reaction-utils` -> `swifter` -> `dask[dataframe]` -
> refuses numpy 1.x from version 26.0.0 onwards and declares no numpy requirement of its
> own, so no installer can rule the combination out. Every entry point then fails on
> import with `ImportError: pyarrow requires NumPy 2.0 or newer`. Only python 3.11 and
> 3.12 can run into it, since pyarrow 26 itself requires python 3.11 or newer and no
> installer will select it on 3.10. This repository bounds pyarrow in `pyproject.toml`,
> but the packages published on pypi do not, so add the bound yourself alongside
> whichever of the two commands above you used:
>
>     python -m pip install "pyarrow<26"

Check the installation with

    aizynthcli -h

### For developers

First clone the repository using Git.

Then execute the following commands in the root of the repository

    conda env create -f env-dev.yml
    conda activate aizynth-dev
    poetry install --all-extras

the `aizynthfinder` package is now installed in editable mode.

Alternatively, with [uv](https://docs.astral.sh/uv/) instead of conda and poetry

    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install -e ".[all]"

Activate the environment, as above, rather than calling the executables in `.venv/bin`
through their full paths: `aizynthapp` starts `jupyter` as a subprocess and will not
find it on an unmodified `PATH`. Prefixing each command with `uv run` works too.

Note that the development tools are declared in `[tool.poetry.dev-dependencies]`, a
table that only `poetry` reads, so the commands above install the package and its
extras but no test or lint tooling. To run the test suite from a `uv` environment,
install those as well

    uv pip install invoke pytest pytest-black pytest-cov pytest-datadir pytest-mock pytest-mccabe


## Usage

### 1. Download the data files

Before you can run a search you need

    1. A stock file
    2. A trained expansion policy network
    3. A trained filter policy network (optional)

All of them, together with a ready-made ``config.yml``, are downloaded by

```
download_public_data my_folder
```

where ``my_folder`` is the folder that you want download to; it is created if it does
not exist. The download is about 800 MB. The ``config.yml`` that is written contains
absolute paths, so if you move the folder later, either run the command again or edit
the paths in the file.

The command above fetches the current expansion and filter models, which are in ONNX
format. The data published alongside the papers is still available on figshare
([models](https://figshare.com/articles/AiZynthFinder_a_fast_robust_and_flexible_open-source_software_for_retrosynthetic_planning/12334577),
[filter policy](https://figshare.com/articles/dataset/A_quick_policy_to_filter_reactions_based_on_feasibility_in_AI-guided_retrosynthetic_planning/13280507)),
but the *policy model* files there are older Keras HDF5 files, which can only be loaded
by an installation that includes the optional `tf` extra. Prefer `download_public_data`.
(This applies to the model files only - stock files such as ``zinc_stock.hdf5`` are
plain pandas HDF5 tables and need no extra.)

Model inference runs on the CPU by default. On a machine with a CUDA-capable GPU,
the policy models can run on it instead:

```
python -m pip uninstall onnxruntime
python -m pip install onnxruntime-gpu
```

Expect little from this. With the public models on a 12-core CPU, inference was
measured at 6.7% of total search time, which is the ceiling on what a GPU can
save; most of a search goes on reaction-template application, which stays on the
CPU regardless. Measure your own workload before installing a 250 MB wheel.

The two runtimes cannot be installed together, since they ship the same
`onnxruntime` package; `onnxruntime-gpu` includes the CPU provider as well. Only
NVIDIA GPUs are supported, there are no macOS wheels, and recent releases cover
Python 3.11 and newer only. Set `AIZYNTHFINDER_USE_GPU=0` to force CPU execution.
See `docs/gpu.rst` for the measurements and for how to confirm which device is
actually in use.

### 2. Run a search

The package installs the `aizynthcli` and `aizynthapp` tools
as interfaces to the algorithm:

    aizynthcli --config my_folder/config.yml --smiles smiles.txt
    aizynthapp --config my_folder/config.yml

`--smiles` accepts either the path of a file holding one SMILES per line, or a single
SMILES string given directly on the command line:

    aizynthcli --config my_folder/config.yml --smiles "CC(=O)Oc1ccccc1C(=O)O"

`aizynthapp` launches a Jupyter notebook as a subprocess and therefore needs `jupyter`
on your `PATH`: activate the environment rather than calling the executable through its
full path.

Given no `--output`, `aizynthapp` writes its notebook into a temporary directory of its
own and roots the notebook server there, so the file browser lists that directory alone
rather than the whole system temporary directory. That is a tidier listing, not a
sandbox: the kernel runs as you and a notebook cell can still read and write any file
you can. The notebook itself is temporary and is left behind in the system temporary
directory; pass `--output` to keep it somewhere permanent, in which case
`aizynthapp` only writes the file and you start Jupyter yourself:

    aizynthapp --config my_folder/config.yml --output my_folder/aizynth_gui.ipynb
    jupyter notebook my_folder/aizynth_gui.ipynb

Consult the documentation [here](https://molecularai.github.io/aizynthfinder/) for more information.

## Development

### Testing

Tests uses the ``pytest`` package, and is installed by `poetry`

Run the tests using:

    pytest -v

The full command run on the CI server is available through an `invoke` command

    invoke full-tests

 ### Documentation generation

The documentation is generated by Sphinx from hand-written tutorials and docstrings

The HTML documentation can be generated by

    invoke build-docs

## Contributing

We welcome contributions, in the form of issues or pull requests.

If you have a question or want to report a bug, please submit an issue.


To contribute with code to the project, follow these steps:

1. Fork this repository.
2. Create a branch: `git checkout -b <branch_name>`.
3. Make your changes and commit them: `git commit -m '<commit_message>'`
4. Push to the remote branch: `git push`
5. Create the pull request.

Please use ``black`` package for formatting, and follow ``pep8`` style guide.


## Contributors

* [@SGenheden](https://www.github.com/SGenheden)
* [@lakshidaa](https://github.com/Lakshidaa)
* [@helenlai](https://github.com/helenlai)
* [@EBjerrum](https://www.github.com/EBjerrum)
* [@A-Thakkar](https://www.github.com/A-Thakkar)
* [@benteb](https://www.github.com/benteb)

The contributors have limited time for support questions, but please do not hesitate to submit an issue (see above).

## License

The software is licensed under the MIT license (see LICENSE file), and is free and provided as-is.

## References

1. Thakkar A, Kogej T, Reymond J-L, et al (2019) Datasets and their influence on the development of computer assisted synthesis planning tools in the pharmaceutical domain. Chem Sci. https://doi.org/10.1039/C9SC04944D
2. Genheden S, Thakkar A, Chadimova V, et al (2020) AiZynthFinder: a fast, robust and flexible open-source software for retrosynthetic planning. ChemRxiv. Preprint. https://doi.org/10.26434/chemrxiv.12465371.v1