"""General utilities for FOWT-ML, e.g. saving and loading fitted models."""

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
import numpy as np
import skops.io as sio
import skorch
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from safetensors.torch import save_file
from sklearn.base import BaseEstimator
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from skorch.probabilistic import GPRegressor
import fowt_ml
from fowt_ml.base import is_fitted
from fowt_ml.gaussian_process import MultitaskGPModelApproximate
from fowt_ml.gaussian_process import SklearnGPRegressor
from fowt_ml.neural_network import GenericRNNModule
from fowt_ml.neural_network import NeuralNetwork

# =====================================================
# SECTION: Constants
# =====================================================

SAFETENSORS_SUFFIX = ".safetensors"
SKOPS_SUFFIX = ".skops"

# name of the tensor holding the skops bytes of the sklearn wrapper, if any
_WRAPPER_KEY = "wrapper.skops"

# types outside skops' default trusted set, that some FOWT-ML models need
_SKOPS_TRUSTED_TYPES = {
    "sklearn.tree._tree.Tree",
    "sklearn.neural_network._stochastic_optimizers.AdamOptimizer",
    "sklearn.neural_network._stochastic_optimizers.SGDOptimizer",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBRegressor",
    "fowt_ml.base.TimeSeriesStandardScaler",
}

_RNN_MODEL_NAMES = {
    torch.nn.RNN: "RNNRegressor",
    torch.nn.LSTM: "LSTMRegressor",
    torch.nn.GRU: "GRURegressor",
}


# =====================================================
# SECTION: Saving and loading models
# =====================================================


def save_model(
    model: BaseEstimator | Mapping[str, BaseEstimator], path: str | Path
) -> Path:
    """Save a fitted model, or a dict of fitted models.

    A single model is saved to one file. A dict of models, e.g. from
    `Pipeline.compare_models`, is saved to the directory `path`,
    with one file per model named after its key.

    Models are saved in one of two non-pickle formats, depending on the family:

    - torch-backed (skorch) models, e.g. `RNNRegressor`, `LSTMRegressor`,
      `GRURegressor` and `SklearnGPRegressor`, are saved with
      [safetensors](https://github.com/safetensors/safetensors) (`.safetensors`).
      Weights are stored as tensors and the settings needed to rebuild the
      network are stored as JSON metadata. Any sklearn wrapper around the network
      (e.g. the data scalers added by `BaseModel.use_scaled_data`) is stored with
      skops, inside the same file. Only plain (JSON) settings are saved, so
      components such as a custom criterion or optimizer revert to FOWT-ML's
      defaults on load.
    - all other (sklearn and XGBoost) models are saved with
      [skops](https://skops.readthedocs.io) (`.skops`), which stores sklearn
      objects in a secure format and only loads types that are explicitly trusted.

    Returns path of the saved file, or of the directory for a dict.
    """
    path = Path(path)

    # save each model of a dict to its own file
    if isinstance(model, Mapping):
        path.mkdir(parents=True, exist_ok=True)
        for name, single_model in model.items():
            save_model(single_model, path / name)
        return path

    if not is_fitted(model):
        raise ValueError("Only fitted models can be saved.")

    # append the suffix unless already there; anything else (e.g. "model.v2") is
    # taken to be part of the name
    torch_backed = _is_torch_backed(model)
    suffix = SAFETENSORS_SUFFIX if torch_backed else SKOPS_SUFFIX
    if path.suffix != suffix:
        path = path.with_name(path.name + suffix)
    path.parent.mkdir(parents=True, exist_ok=True)

    if torch_backed:
        _save_safetensors(model, path)
    else:
        path.write_bytes(_skops_dumps(model))
    return path


def load_model(path: str | Path) -> BaseEstimator | dict[str, BaseEstimator]:
    """Load a model saved with `save_model`.

    A file path returns the model. A directory returns a dict of all models
    saved in it, keyed by file name without suffix.

    N.B. loaded torch-backed models have no optimizer state or training history,
    so training can't resume exactly where it stopped.
    """
    path = Path(path)

    # load every model file of a directory
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.suffix in {SAFETENSORS_SUFFIX, SKOPS_SUFFIX}
        )
        if not files:
            raise FileNotFoundError(f"No saved models found in {path}.")
        return {p.stem: load_model(p) for p in files}

    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    if path.suffix == SAFETENSORS_SUFFIX:
        return _load_safetensors(path)
    if path.suffix == SKOPS_SUFFIX:
        return _skops_loads(path.read_bytes())
    raise ValueError(
        f"Unknown model file suffix '{path.suffix}'. "
        f"Expected '{SAFETENSORS_SUFFIX}' or '{SKOPS_SUFFIX}'."
    )


def _is_torch_backed(model: BaseEstimator) -> bool:
    """Return whether the model is, or wraps, a skorch (torch) network."""
    if isinstance(model, skorch.NeuralNet):
        return True
    params = model.get_params(deep=True) if hasattr(model, "get_params") else {}
    return any(isinstance(v, skorch.NeuralNet) for v in params.values())


def _check_skops_types(untrusted: list[str]) -> None:
    """Raise if a skops file holds types outside FOWT-ML's trusted list."""
    if unknown := sorted(set(untrusted) - _SKOPS_TRUSTED_TYPES):
        raise TypeError(
            f"Refusing to (de)serialise types not trusted by FOWT-ML: {unknown}."
        )


def _skops_dumps(obj: Any) -> bytes:
    """Serialise an object with skops, refusing types `load_model` would refuse.

    The check runs before anything is written, so a file that `load_model` would
    refuse is never made.
    """
    data = sio.dumps(obj)
    _check_skops_types(sio.get_untrusted_types(data=data))
    return data


def _skops_loads(data: bytes) -> Any:
    """Deserialise skops bytes, trusting only FOWT-ML's trusted types."""
    untrusted = sio.get_untrusted_types(data=data)
    _check_skops_types(untrusted)
    return sio.loads(data, trusted=untrusted)


def _save_safetensors(model: BaseEstimator, path: Path) -> None:
    """Save a torch-backed model as tensors plus a JSON spec in the metadata."""
    net, wrapper = _split_wrapper(model)
    spec, tensors = _net_state(net)

    # the wrapper is plain sklearn, so it is stored with skops; its bytes go in
    # a tensor so the model stays a single file
    if wrapper is not None:
        data = bytearray(_skops_dumps(wrapper))
        tensors[_WRAPPER_KEY] = torch.frombuffer(data, dtype=torch.uint8)

    # clone so no two tensors share memory, which safetensors refuses to save
    tensors = {k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()}
    metadata = {"fowt_ml_version": fowt_ml.__version__, "spec": json.dumps(spec)}
    save_file(tensors, path, metadata=metadata)


def _load_safetensors(path: Path) -> BaseEstimator:
    """Rebuild a torch-backed model from a safetensors file."""
    with safe_open(path, framework="pt") as f:
        spec = json.loads(f.metadata()["spec"])
    tensors = load_file(path)

    net = _rebuild_net(spec, tensors)
    if _WRAPPER_KEY not in tensors:
        return net

    # put the network back into the wrapper, see `_split_wrapper`
    model = _skops_loads(tensors[_WRAPPER_KEY].numpy().tobytes())
    step_name, _ = model.regressor_.steps[-1]
    model.regressor_.steps[-1] = (step_name, net)
    model.regressor = clone(model.regressor_)
    return model


def _split_wrapper(
    model: BaseEstimator,
) -> tuple[skorch.NeuralNet, TransformedTargetRegressor | None]:
    """Split a model into its network and the sklearn wrapper around it (or None)."""
    if isinstance(model, skorch.NeuralNet):
        return model, None

    # the wrapping made by `BaseModel.use_scaled_data`, i.e. a target transformer
    # around a pipeline that ends in the network
    regressor = getattr(model, "regressor_", None)
    if (
        isinstance(model, TransformedTargetRegressor)
        and isinstance(regressor, Pipeline)
        and isinstance(regressor.steps[-1][1], skorch.NeuralNet)
    ):
        step_name, net = regressor.steps[-1]
        stripped = copy.copy(regressor)
        stripped.steps = [*regressor.steps[:-1], (step_name, "passthrough")]
        wrapper = copy.copy(model)
        wrapper.regressor_ = stripped

        # the unfitted template also holds a network, it is recreated on load
        wrapper.regressor = None
        return net, wrapper
    raise TypeError(
        "Torch-backed models can only be saved as a bare skorch network or as "
        "wrapped by `BaseModel.use_scaled_data`."
    )


def _net_model_name(net: skorch.NeuralNet) -> str:
    """Return the FOWT-ML model name of a skorch network."""
    if isinstance(net, GPRegressor) and net.module is MultitaskGPModelApproximate:
        return "SklearnGPRegressor"
    if net.module is GenericRNNModule:
        rnn_model = net.get_params(deep=False).get("module__rnn_model")
        if rnn_model in _RNN_MODEL_NAMES:
            return _RNN_MODEL_NAMES[rnn_model]
    raise TypeError(
        f"Saving {type(net).__name__} with module {net.module} is not supported; "
        "only FOWT-ML's RNN-like and Gaussian process models are."
    )


def _is_json(value: Any) -> bool:
    """Return whether the value can be stored as JSON."""
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def _net_state(net: skorch.NeuralNet) -> tuple[dict, dict[str, torch.Tensor]]:
    """Return the JSON spec and the tensors that describe a fitted network."""
    model_name = _net_model_name(net)
    # numpy scalars can't be stored as JSON as they are, private params are skipped
    params = {
        k: v.item() if isinstance(v, np.generic) else v
        for k, v in net.get_params(deep=False).items()
        if not k.startswith("_")
    }

    # the gaussian process learns its inducing points, so their values are in the
    # state dict and only their shape is needed to rebuild the network
    inducing_points = params.pop("module__inducing_points", None)
    spec = {"model_name": model_name}
    if inducing_points is not None:
        spec["inducing_points_shape"] = list(np.shape(inducing_points))

    # only plain params go into the spec, components (classes, objects) are
    # left out and rebuilt with FOWT-ML's defaults on load
    spec["params"] = {k: v for k, v in params.items() if _is_json(v)}

    # weights (plus the likelihood for the gaussian process)
    tensors = {f"module.{k}": v for k, v in net.module_.state_dict().items()}
    if hasattr(net, "likelihood_"):
        tensors |= {
            f"likelihood.{k}": v for k, v in net.likelihood_.state_dict().items()
        }
    return spec, tensors


def _build_net(
    model_name: str, params: dict[str, Any], inducing_points: Any = None
) -> skorch.NeuralNet:
    """Build an unfitted network from its FOWT-ML name and params."""
    if model_name in NeuralNetwork.RNN_LIKE_NAMES:
        net = NeuralNetwork.ESTIMATOR_NAMES[model_name](
            input_size=params["module__input_size"],
            hidden_size=params["module__hidden_size"],
            output_size=params["module__output_size"],
        )
    elif model_name == "SklearnGPRegressor":
        net = SklearnGPRegressor(
            inducing_points=inducing_points,
            num_latents=params["module__num_latents"],
            num_tasks=params["module__num_tasks"],
            num_training_samples=params["criterion__num_data"],
        )
    else:
        raise ValueError(f"Unknown torch-backed model '{model_name}'.")
    return net.set_params(**params)


def _rebuild_net(spec: dict, tensors: dict[str, torch.Tensor]) -> skorch.NeuralNet:
    """Rebuild a fitted network from its spec and saved tensors."""
    shape = spec.get("inducing_points_shape")
    inducing_points = None if shape is None else torch.zeros(shape)

    # always load onto the CPU, so a model trained on a GPU still loads on a
    # machine without one
    # TODO: revisit once GPU usage is supported properly (#38)
    params = {**spec["params"], "device": "cpu"}
    net = _build_net(spec["model_name"], params, inducing_points)
    net.initialize()
    net.module_.load_state_dict(_with_prefix(tensors, "module."))
    if hasattr(net, "likelihood_"):
        net.likelihood_.load_state_dict(_with_prefix(tensors, "likelihood."))
    return net


def _with_prefix(tensors: dict[str, torch.Tensor], prefix: str) -> dict:
    """Return the tensors whose keys start with `prefix`, with it removed."""
    return {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}
