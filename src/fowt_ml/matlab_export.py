"""Export fitted models for inference in MATLAB and Simulink.

The model's parameters are written to a `.mat` file, laid out so that plain MATLAB
functions can predict with them.
"""

import logging
from pathlib import Path
import numpy as np
import scipy.io
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import Lars
from sklearn.linear_model import Lasso
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import fowt_ml
from fowt_ml.base import is_fitted

logger = logging.getLogger(__name__)

# =====================================================
# SECTION: Constants
# =====================================================

# N.B. constants below are based off assumption that MATLAB/Simulink needs fixed structs
# e.g. an MLP with a fixed number of layers, and that the structs should use
# numeric codes rather than strings for model types and activation
# TODO: will get a better idea when the MATLAB functions are written in a future PR

# numeric codes, so predicting in MATLAB never needs to compare strings
MODEL_TYPES = {"linear": 1, "mlp": 2}
ACTIVATIONS = {"identity": 0, "relu": 1, "tanh": 2, "logistic": 3}

# number of weight layers in the exported MLP struct
MLP_MAX_LAYERS = 8  # TODO: 8 is somewhat arbitrary, but generous; revisit later?

_LINEAR_TYPES = (LinearRegression, Ridge, Lasso, ElasticNet, Lars)


# =====================================================
# SECTION: Export
# =====================================================


def export_matlab(model: BaseEstimator, path: str | Path) -> Path:
    """Export a fitted model as a folder for MATLAB and Simulink.

    Writes a README and a `.mat` file named after the folder (e.g.
    `ridge_v2/ridge_v2.mat`), and returns the path of the `.mat` file.

    The `.mat` file holds `fowt_info` (text metadata) and `fowt_model` (numbers
    only): `model_type` (see `MODEL_TYPES`), `n_features`, `n_targets`, the
    scalers `x_mean`, `x_scale`, `y_mean`, `y_scale` (one value per feature or
    target; 0 and 1 if unscaled) and the parameters. A linear model has `W` and `b`, for
    `Y = X * W + b` on scaled `X`. An MLP has `n_layers`, `activations` (see
    `ACTIVATIONS`) and layers `W1, b1, ...` up to `MLP_MAX_LAYERS`, padded with
    identity layers if necessary (padding keeps fields consistent for MATLAB).
    """
    path = Path(path)
    if not is_fitted(model):
        raise ValueError("Only fitted models can be exported.")

    # split off the scalers, then get the estimator's own parameters
    x_scaler, estimator, y_scaler = _unwrap(model)
    if isinstance(estimator, _LINEAR_TYPES):
        model_type, fields = _linear_fields(estimator)
    elif isinstance(estimator, MLPRegressor):
        model_type, fields = _mlp_fields(estimator)
    else:
        raise TypeError(
            f"Exporting {type(estimator).__name__} to MATLAB is not supported; "
            "only linear models and MLPRegressor are."
        )
    n_features = int(estimator.n_features_in_)
    if model_type == MODEL_TYPES["linear"]:
        n_targets = int(fields["b"].shape[1])
    else:
        n_targets = int(estimator.n_outputs_)

    # build the struct
    x_mean, x_scale = _scaler_fields(x_scaler, n_features)
    y_mean, y_scale = _scaler_fields(y_scaler, n_targets)
    struct = {
        "model_type": model_type,
        "n_features": n_features,
        "n_targets": n_targets,
        "x_mean": x_mean,
        "x_scale": x_scale,
        "y_mean": y_mean,
        "y_scale": y_scale,
        **fields,
    }
    # convert all values to 2D arrays
    struct = {
        k: np.atleast_2d(np.asarray(v, dtype=np.float64)) for k, v in struct.items()
    }
    model_name = type(estimator).__name__
    info = {
        "model_name": model_name,
        "fowt_ml_version": fowt_ml.__version__,
    }

    # write the folder
    path.mkdir(parents=True, exist_ok=True)
    mat_file = path / f"{path.name}.mat"
    scipy.io.savemat(
        mat_file,
        {"fowt_model": struct, "fowt_info": info},
        do_compression=False,
        oned_as="row",
    )
    readme = _readme(model_name, n_features, n_targets, mat_file.name)
    (path / "README.md").write_text(readme)
    logger.info(f"Exported {model_name} for MATLAB to {mat_file}")
    return mat_file


# =====================================================
# SECTION: Helpers
# =====================================================

## unwrapping


def _unwrap(
    model: BaseEstimator,
) -> tuple[StandardScaler | None, BaseEstimator, StandardScaler | None]:
    """Split a model into its input scaler, estimator and target scaler.

    Handles the wrapping made by `BaseModel.use_scaled_data`, i.e. a target
    transformer around a pipeline of a scaler and the estimator, and the
    simpler cases of either part alone. Missing scalers are returned as None.
    """
    y_scaler = None
    if isinstance(model, TransformedTargetRegressor):
        y_scaler = _check_scaler(model.transformer_)
        model = model.regressor_

    x_scaler = None
    if isinstance(model, Pipeline):
        *steps, (_, model) = model.steps
        if len(steps) > 1:
            raise TypeError(
                "Only pipelines of a single StandardScaler and an estimator can be "
                "exported to MATLAB."
            )
        if steps and steps[0][1] not in {None, "passthrough"}:
            x_scaler = _check_scaler(steps[0][1])
    return x_scaler, model, y_scaler


def _check_scaler(scaler: object) -> StandardScaler:
    """Return the scaler if it can be exported, else raise."""
    # exact type, as e.g. `TimeSeriesStandardScaler` subclasses it for 3D data
    # TODO: allow `TimeSeriesStandardScaler` once RNN export is supported
    if type(scaler) is not StandardScaler:
        raise TypeError(
            f"Exporting the scaler {type(scaler).__name__} to MATLAB is not "
            "supported; only StandardScaler on 2D data is."
        )
    return scaler


## model parameters


def _scaler_fields(
    scaler: StandardScaler | None, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and scale row vectors of a scaler.

    A missing scaler, or one fitted without centring or scaling, is exported as
    the identity, i.e. a mean of 0 and a scale of 1, which is exact in floating
    point.
    """
    mean = np.zeros((1, n))
    scale = np.ones((1, n))
    if scaler is not None and scaler.mean_ is not None:
        mean = np.reshape(scaler.mean_, (1, n))
    if scaler is not None and scaler.scale_ is not None:
        scale = np.reshape(scaler.scale_, (1, n))
    return mean, scale


def _linear_fields(estimator: BaseEstimator) -> tuple[int, dict]:
    """Return the model type and struct fields of a linear model."""
    # `coef_` is (n_targets, n_features), or (n_features,) for a single target
    weights = np.atleast_2d(estimator.coef_).T
    n_targets = weights.shape[1]

    # `intercept_` is a scalar for a single target or without an intercept
    intercept = np.ravel(estimator.intercept_)
    bias = np.broadcast_to(intercept, (n_targets,)).reshape(1, n_targets)
    fields = {"W": weights, "b": bias}
    return MODEL_TYPES["linear"], fields


def _mlp_fields(estimator: MLPRegressor) -> tuple[int, dict]:
    """Return the model type and struct fields of an MLP."""
    n_layers = len(estimator.coefs_)
    if n_layers > MLP_MAX_LAYERS:
        raise TypeError(
            f"Exporting an MLP with {n_layers - 1} hidden layers to MATLAB is not "
            f"supported; at most {MLP_MAX_LAYERS - 1} are."
        )
    for activation in (estimator.activation, estimator.out_activation_):
        if activation not in ACTIVATIONS:
            raise TypeError(f"Unknown MLP activation '{activation}'.")

    fields: dict = {"n_layers": n_layers}
    activations = np.full((1, MLP_MAX_LAYERS), ACTIVATIONS["identity"])
    for i, (weights, bias) in enumerate(
        zip(estimator.coefs_, estimator.intercepts_, strict=True)
    ):
        fields[f"W{i + 1}"] = weights
        fields[f"b{i + 1}"] = np.reshape(bias, (1, -1))
        is_last = i == n_layers - 1
        activation = estimator.out_activation_ if is_last else estimator.activation
        activations[0, i] = ACTIVATIONS[activation]

    # pad with identity layers, so every MLP has the same fields
    n_outputs = estimator.coefs_[-1].shape[1]
    for i in range(n_layers, MLP_MAX_LAYERS):
        fields[f"W{i + 1}"] = np.eye(n_outputs)
        fields[f"b{i + 1}"] = np.zeros((1, n_outputs))
    fields["activations"] = activations
    return MODEL_TYPES["mlp"], fields


## readme


def _readme(
    model_name: str, n_features: int, n_targets: int, mat_file_name: str
) -> str:
    """Return the README text of an exported folder."""
    return f"""# FOWT-ML model for MATLAB/Simulink

Exported with FOWT-ML {fowt_ml.__version__}.

- Model: {model_name}
- Inputs: {n_features} features, in the order used for training
- Outputs: {n_targets} targets, in the order used for training

## Files

- `{mat_file_name}`: the model's parameters, as the struct `fowt_model`
  (numbers only) and the struct `fowt_info` (metadata)

See `fowt_ml.matlab_export.export_matlab` in the FOWT-ML documentation for the
layout of `fowt_model`.
"""
