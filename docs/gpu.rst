GPU acceleration
================

The expansion and filter policies are ONNX models, and they run on the CPU by
default. If a CUDA-capable GPU is present, they can run on it instead.

How much this helps
-------------------

Probably very little. Inference is a small part of a tree search, and the
speed-up available from making it faster is bounded by that share.

Measured with the public USPTO expansion and filter models on a 12-core AMD
Ryzen 9 3900X, over four targets taking 2-9 seconds each, inference accounted
for 4.5-8.9% of total search time, 6.7% in aggregate. Removing inference
altogether would therefore save under 7% of the wall-clock time, and a GPU that
runs it three times faster saves about 4%, which is within the run-to-run
variation of a search.

Restricting the same runs to 4 logical CPUs left the share unchanged, at 6.9%.
A slower CPU does not shift the balance, because the dominant cost scales with
the CPU in the same way: in a profiled run, roughly 60% of the time went on
applying reaction templates through RDKit and ``rdchiral``, which is
single-threaded and never touches the GPU.

Two things would change this conclusion, neither of which holds for the
published models:

* A substantially larger expansion model. The USPTO policy maps a 2048-bit
  fingerprint to 42554 outputs, which is a few milliseconds per call on a CPU.
* Larger batches. The expansion policy batches the molecules expanded at one
  node, which in these runs meant 1 to 4 fingerprints, and the filter policy is
  called with a single reaction at a time. The CPU takes about 5 ms for a batch
  of 1 against 0.22 ms per molecule at a batch of 256, so the device is poorly
  used either way and the transfer overhead of a GPU is proportionally larger.

Measure your own workload before installing the GPU runtime; comparing
``aizynthcli`` wall-clock time with ``AIZYNTHFINDER_USE_GPU=1`` and ``=0`` is
enough to settle it.

Installation
------------

GPU support is not a dependency of this package, because ``onnxruntime`` and
``onnxruntime-gpu`` cannot be installed side by side: both distributions ship
the same ``onnxruntime`` Python package, including the native
``onnxruntime/capi`` extension module, so whichever is installed second
overwrites the other's files. Swap one for the other instead:

.. code-block::

    python -m pip uninstall onnxruntime
    python -m pip install onnxruntime-gpu

``onnxruntime-gpu`` contains the CPU execution provider as well, so inference
still works when no GPU is usable.

Three limitations are worth knowing before you try:

* The Linux wheel is about 250 MB, against 28 MB for the CPU one.
* There are no macOS wheels for ``onnxruntime-gpu``, on any architecture.
* Recent releases publish wheels for Python 3.11 and newer only, so on Python
  3.10 you need an older release.

The GPU build also needs a matching CUDA and cuDNN runtime, which pip does not
install; see the `onnxruntime requirements
<https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html>`_
for the versions that go together.

Only NVIDIA GPUs are supported. The provider requested is
``CUDAExecutionProvider``, so AMD and Intel GPUs fall back to the CPU. ONNX
Runtime does offer vendor-neutral and AMD-specific providers, but they are not
wired up here.

Usage
-----

No configuration is needed. When ``CUDAExecutionProvider`` is available it is
requested first, with ``CPUExecutionProvider`` kept as a fallback. To force CPU
execution, for debugging or for bit-reproducible runs, set:

.. code-block::

    export AIZYNTHFINDER_USE_GPU=0

The variable is read once, when the first model is loaded, and the decision is
then reused for every later model in that process. Set it before starting
``aizynthcli``, or before constructing ``AiZynthFinder`` in a Python session.

Checking what is actually used
------------------------------

``onnxruntime`` does not raise when a requested execution provider fails to
initialise. It reports the failure through its own logger and then runs on
whatever did load, which is normally the CPU. A model therefore loads
successfully whether or not the GPU was really used.

For that reason the providers a session actually loaded are inspected after it
is created, and a warning is logged if the GPU was requested but did not
initialise. Enable detailed logging to see which providers are in use:

.. code-block::

    aizynthcli --config config.yml --smiles smiles.txt --log_to_file

This writes ``aizynthfinder.log`` in the working directory. Look for
``ONNX Runtime active providers`` in it. A line reporting ``GPU active``
confirms the GPU is in use; a warning about ``CUDAExecutionProvider`` failing
to initialise means inference is running on the CPU, usually because the CUDA
or cuDNN runtime libraries are not on the library path.

A failing GPU provider is dropped after the first occurrence, so the warning
appears once rather than on every model load.
