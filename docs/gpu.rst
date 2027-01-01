GPU acceleration
================

The expansion and filter policies are ONNX models, and they run on the CPU by
default. If a CUDA-capable GPU is present, they can run on it instead, which
speeds up model inference.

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

Two limitations are worth knowing before you try:

* There are no macOS wheels for ``onnxruntime-gpu``, on any architecture.
* Recent releases publish wheels for Python 3.11 and newer only, so on Python
  3.10 you need an older release.

The GPU build also needs a matching CUDA and cuDNN runtime, which pip does not
install; see the `onnxruntime requirements
<https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html>`_
for the versions that go together.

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
