""" Tests for the ONNX execution-provider selection used for GPU acceleration
"""
import logging

import onnxruntime
import pytest

from aizynthfinder.utils import models


@pytest.fixture(autouse=True)
def clear_provider_cache(monkeypatch):
    """Isolate the provider decision from cache and environment leakage.

    AIZYNTHFINDER_USE_GPU is removed because the docs tell people to export it,
    and an exported value would otherwise decide these tests' outcome.
    """
    monkeypatch.delenv("AIZYNTHFINDER_USE_GPU", raising=False)
    models._ONNX_PROVIDERS_CACHE = None
    yield
    models._ONNX_PROVIDERS_CACHE = None


class _FakeSession:
    """Stands in for an InferenceSession, which needs a real model file."""

    def __init__(self, active):
        self._active = active

    def get_providers(self):
        return list(self._active)


def test_providers_always_include_cpu_fallback():
    providers = models._get_onnx_providers()

    assert isinstance(providers, list)
    assert providers
    assert "CPUExecutionProvider" in providers


def test_providers_are_cached_after_first_call(mocker):
    detect = mocker.spy(models.onnxruntime, "get_available_providers")

    first = models._get_onnx_providers()
    second = models._get_onnx_providers()

    assert first == second
    assert detect.call_count == 1


def test_returned_providers_do_not_alias_the_cache():
    models._get_onnx_providers().append("BogusExecutionProvider")

    assert "BogusExecutionProvider" not in models._get_onnx_providers()


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "off", ""])
def test_gpu_disabled_by_any_falsy_spelling(monkeypatch, value):
    monkeypatch.setenv("AIZYNTHFINDER_USE_GPU", value)

    assert "CUDAExecutionProvider" not in models._get_onnx_providers()


def test_tensorrt_not_used_even_as_last_resort(monkeypatch):
    monkeypatch.setattr(
        models.onnxruntime,
        "get_available_providers",
        lambda: ["TensorrtExecutionProvider"],
    )

    assert models._get_onnx_providers() == []


def test_cuda_requested_only_when_onnxruntime_provides_it():
    available = onnxruntime.get_available_providers()

    providers = models._get_onnx_providers()

    assert ("CUDAExecutionProvider" in providers) == (
        "CUDAExecutionProvider" in available
    )


def test_cuda_not_requested_when_disabled_by_env_var(monkeypatch):
    monkeypatch.setenv("AIZYNTHFINDER_USE_GPU", "0")

    providers = models._get_onnx_providers()

    assert "CUDAExecutionProvider" not in providers
    assert "CPUExecutionProvider" in providers


def test_tensorrt_is_never_requested(monkeypatch):
    monkeypatch.setattr(
        models.onnxruntime,
        "get_available_providers",
        lambda: [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
    )

    providers = models._get_onnx_providers()

    assert "TensorrtExecutionProvider" not in providers
    assert providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_silent_cpu_fallback_is_reported_and_cuda_dropped(caplog):
    requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    models._ONNX_PROVIDERS_CACHE = list(requested)
    session = _FakeSession(["CPUExecutionProvider"])

    with caplog.at_level(logging.WARNING):
        models._verify_session_providers(session, requested)

    assert "failed to" in caplog.text
    # CUDA is dropped so that later model loads neither retry nor re-report it
    assert models._ONNX_PROVIDERS_CACHE == ["CPUExecutionProvider"]


def test_no_warning_when_cuda_actually_loaded(caplog):
    requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    models._ONNX_PROVIDERS_CACHE = list(requested)
    session = _FakeSession(["CUDAExecutionProvider", "CPUExecutionProvider"])

    with caplog.at_level(logging.WARNING):
        models._verify_session_providers(session, requested)

    assert caplog.text == ""
    assert models._ONNX_PROVIDERS_CACHE == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_local_onnx_model_requests_providers_and_verifies_them(mocker):
    session = mocker.MagicMock()
    session.get_inputs.return_value = [mocker.MagicMock(shape=[None, 16])]
    session.get_outputs.return_value = [mocker.MagicMock(shape=[None, 4])]
    make_session = mocker.patch.object(
        models.onnxruntime, "InferenceSession", return_value=session
    )
    verify = mocker.patch.object(models, "_verify_session_providers")

    model = models.LocalOnnxModel("dummy.onnx")

    providers = make_session.call_args.kwargs["providers"]
    assert providers == models._get_onnx_providers()
    verify.assert_called_once_with(model.model, providers)


def test_no_warning_when_cpu_was_the_only_request(caplog):
    requested = ["CPUExecutionProvider"]
    models._ONNX_PROVIDERS_CACHE = list(requested)
    session = _FakeSession(["CPUExecutionProvider"])

    with caplog.at_level(logging.WARNING):
        models._verify_session_providers(session, requested)

    assert caplog.text == ""
    assert models._ONNX_PROVIDERS_CACHE == ["CPUExecutionProvider"]
