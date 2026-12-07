import numpy as np
import pytest
import skops.io as sio
from sklearn.preprocessing import FunctionTransformer
from fowt_ml import EnsembleModel
from fowt_ml import LinearModels
from fowt_ml import NeuralNetwork
from fowt_ml import SparseGaussianModel
from fowt_ml import XGBoost
from fowt_ml.datasets import create_segments
from fowt_ml.utils import load_model
from fowt_ml.utils import save_model

N_FEATURES = 4
N_TARGETS = 2

# one model per family, i.e. per save path and set of trusted skops types
# model name: (model class, kwargs, expected file suffix)
MODELS = {
    "LinearRegression": (LinearModels, {}, ".skops"),
    "RandomForest": (EnsembleModel, {"n_estimators": 3, "max_depth": 3}, ".skops"),
    "XGBoostRegression": (XGBoost, {"n_estimators": 3}, ".skops"),
    "MultilayerPerceptron": (
        NeuralNetwork,
        {"hidden_layer_sizes": 5, "max_iter": 5},
        ".skops",
    ),
    "LSTMRegressor": (
        NeuralNetwork,
        {
            "input_size": N_FEATURES,
            "hidden_size": 8,
            "num_layers": 2,
            "output_size": N_TARGETS,
            "max_epochs": 2,
        },
        ".safetensors",
    ),
    "SklearnGPRegressor": (
        SparseGaussianModel,
        {
            "inducing_points": 5,  # replaced by data in `_fit`
            "num_latents": 2,
            "num_tasks": N_TARGETS,
            "num_training_samples": 100,
            "max_epochs": 2,
        },
        ".safetensors",
    ),
}


def _custom_function(x):
    # stands in for any user-written function
    # and is not in the list of trusted types for skops
    return x


@pytest.fixture(name="data")
def fixture_data():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, N_FEATURES)).astype(np.float32)
    y = rng.normal(size=(100, N_TARGETS)).astype(np.float32)
    return x, y


def _fit(name, x, y, scaled=False, data_3d=False):
    model_class, kwargs, _ = MODELS[name]
    kwargs = dict(kwargs)
    if name == "SklearnGPRegressor":
        kwargs["inducing_points"] = x[: kwargs["inducing_points"]]
    model = model_class(name, **kwargs)
    if scaled:
        model.use_scaled_data(data_3d=data_3d)
    model.estimator.fit(x, y)
    return model.estimator


def _predict(model, x):
    return np.asarray(model.predict(x))


@pytest.mark.parametrize("scaled", [True, False], ids=["scaled", "unscaled"])
@pytest.mark.parametrize("name", MODELS)
def test_round_trip(tmp_path, data, name, scaled):
    x, y = data
    model = _fit(name, x, y, scaled)

    path = save_model(model, tmp_path / "model")
    assert path == tmp_path / f"model{MODELS[name][2]}"

    loaded = load_model(path)
    assert type(loaded) is type(model)
    np.testing.assert_allclose(_predict(loaded, x), _predict(model, x), rtol=1e-6)


def test_round_trip_segmented_rnn(tmp_path, data):
    # RNNs trained on 3D segments use `TimeSeriesStandardScaler`
    # which skops only loads becuase it is in list of trusted types
    # separate from `test_round_trip` because only RNNs take 3D input
    x, y = data
    x_seg = create_segments(x, 5)
    model = _fit("LSTMRegressor", x_seg, y[4:], scaled=True, data_3d=True)

    loaded = load_model(save_model(model, tmp_path / "lstm"))
    np.testing.assert_allclose(
        _predict(loaded, x_seg), _predict(model, x_seg), rtol=1e-6
    )


def test_round_trip_dict(tmp_path, data):
    x, y = data
    models = {
        "LinearRegression": _fit("LinearRegression", x, y, scaled=True),
        "LSTMRegressor_1": _fit("LSTMRegressor", x, y, scaled=True),
    }

    loaded = load_model(save_model(models, tmp_path / "models"))
    assert set(loaded) == set(models)
    for key, model in models.items():
        np.testing.assert_allclose(
            _predict(loaded[key], x), _predict(model, x), rtol=1e-6
        )


def test_untrusted_type(tmp_path, data):
    # a custom function is not in the trusted list, so neither saved nor loaded
    model = FunctionTransformer(_custom_function).fit(data[0])
    with pytest.raises(TypeError, match="not trusted"):
        save_model(model, tmp_path / "m")

    path = tmp_path / "m.skops"
    sio.dump(model, path)
    with pytest.raises(TypeError, match="not trusted"):
        load_model(path)
