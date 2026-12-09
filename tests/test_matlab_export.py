import numpy as np
import pytest
import scipy.io
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from fowt_ml import LinearModels
from fowt_ml import NeuralNetwork
from fowt_ml.base import TimeSeriesStandardScaler
from fowt_ml.matlab_export import ACTIVATIONS
from fowt_ml.matlab_export import MLP_MAX_LAYERS
from fowt_ml.matlab_export import MODEL_TYPES
from fowt_ml.matlab_export import export_matlab

# MLPs are trained briefly, as only the export is under test
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

N_FEATURES = 4
N_TARGETS = 2


@pytest.fixture(name="data")
def fixture_data():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(50, N_FEATURES))
    y = rng.normal(size=(50, N_TARGETS))
    return x, y


def _load_struct(mat_file):
    contents = scipy.io.loadmat(mat_file, struct_as_record=False)
    return contents["fowt_model"][0, 0]


# numpy versions of the activations, keyed by their exported codes
_ACTIVATION_FUNCS = {
    ACTIVATIONS["identity"]: lambda z: z,
    ACTIVATIONS["relu"]: lambda z: np.maximum(z, 0),
    ACTIVATIONS["tanh"]: np.tanh,
    ACTIVATIONS["logistic"]: lambda z: 1 / (1 + np.exp(-z)),
}


def _predict_from_struct(struct, x):
    """Predict with only the exported struct, mimicing what the MATLAB code will do."""
    z = (x - struct.x_mean) / struct.x_scale
    if struct.model_type.item() == MODEL_TYPES["linear"]:
        z = z @ struct.W + struct.b
    else:
        for i in range(1, MLP_MAX_LAYERS + 1):
            activation = _ACTIVATION_FUNCS[int(struct.activations[0, i - 1])]
            z = activation(z @ getattr(struct, f"W{i}") + getattr(struct, f"b{i}"))
    return z * struct.y_scale + struct.y_mean


def _assert_predictions_match(model, x, mat_file):
    """Check that predicting from the export matches the fitted model."""
    expected = np.reshape(model.predict(x), (len(x), -1))
    actual = _predict_from_struct(_load_struct(mat_file), x)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_export_files(data, tmp_path):
    model = LinearRegression().fit(*data)
    mat_file = export_matlab(model, tmp_path / "my_model")

    # the .mat file is named after its folder
    assert mat_file == tmp_path / "my_model" / "my_model.mat"
    assert {p.name for p in mat_file.parent.iterdir()} == {"my_model.mat", "README.md"}


def test_export_linear(data, tmp_path):
    model = LinearModels("LinearRegression").use_scaled_data().estimator.fit(*data)
    struct = _load_struct(export_matlab(model, tmp_path))

    # parameters are oriented for `X * W + b`, with X as (n_samples, n_features)
    linear = model.regressor_.named_steps["model"]
    assert struct.model_type.item() == MODEL_TYPES["linear"]
    np.testing.assert_array_equal(struct.W, linear.coef_.T)
    np.testing.assert_array_equal(struct.b, linear.intercept_[None, :])

    # scalers
    x_scaler = model.regressor_.named_steps["scaler"]
    np.testing.assert_array_equal(struct.x_mean, x_scaler.mean_[None, :])
    np.testing.assert_array_equal(struct.x_scale, x_scaler.scale_[None, :])
    np.testing.assert_array_equal(struct.y_mean, model.transformer_.mean_[None, :])
    np.testing.assert_array_equal(struct.y_scale, model.transformer_.scale_[None, :])


def test_export_unscaled(data, tmp_path):
    model = LinearRegression().fit(*data)
    struct = _load_struct(export_matlab(model, tmp_path))

    # identity scalers, i.e. scaling has no effect
    np.testing.assert_array_equal(struct.x_mean, np.zeros((1, N_FEATURES)))
    np.testing.assert_array_equal(struct.x_scale, np.ones((1, N_FEATURES)))
    np.testing.assert_array_equal(struct.y_mean, np.zeros((1, N_TARGETS)))
    np.testing.assert_array_equal(struct.y_scale, np.ones((1, N_TARGETS)))


def test_export_mlp(data, tmp_path):
    model = MLPRegressor(hidden_layer_sizes=(5, 3), activation="tanh", max_iter=5)
    model.fit(*data)
    struct = _load_struct(export_matlab(model, tmp_path))

    assert struct.model_type.item() == MODEL_TYPES["mlp"]
    assert struct.n_layers.item() == 3
    for i, (weights, bias) in enumerate(
        zip(model.coefs_, model.intercepts_, strict=True), 1
    ):
        np.testing.assert_array_equal(getattr(struct, f"W{i}"), weights)
        np.testing.assert_array_equal(getattr(struct, f"b{i}"), bias[None, :])

    # hidden layers use tanh; the output layer and the padding pass values through
    tanh, identity = ACTIVATIONS["tanh"], ACTIVATIONS["identity"]
    expected = [tanh, tanh] + [identity] * (MLP_MAX_LAYERS - 2)
    np.testing.assert_array_equal(struct.activations, [expected])
    for i in range(4, MLP_MAX_LAYERS + 1):
        np.testing.assert_array_equal(getattr(struct, f"W{i}"), np.eye(N_TARGETS))
        np.testing.assert_array_equal(
            getattr(struct, f"b{i}"), np.zeros((1, N_TARGETS))
        )


@pytest.mark.parametrize(
    "model",
    [
        LinearModels("LinearRegression").estimator,
        LinearModels("LinearRegression").use_scaled_data().estimator,
        LinearModels("LassoRegression").use_scaled_data().estimator,
        Ridge(fit_intercept=False),
        MLPRegressor(hidden_layer_sizes=(5, 3), max_iter=5),
        MLPRegressor(hidden_layer_sizes=(4,), activation="logistic", max_iter=5),
        NeuralNetwork("MultilayerPerceptron").use_scaled_data().estimator,
    ],
    ids=[
        "linear",
        "linear-scaled",
        "lasso-scaled",
        "ridge-no-intercept",
        "mlp-relu",
        "mlp-logistic",
        "mlp-scaled",
    ],
)
@pytest.mark.parametrize("single_target", [False, True], ids=["2d-y", "1d-y"])
def test_export_predictions(data, tmp_path, model, single_target):
    x, y = data
    # a 1D `y` gives differently shaped coefficients and scalers
    if single_target:
        y = y[:, 0]
    model = clone(model).fit(x, y)
    mat_file = export_matlab(model, tmp_path)

    n_targets = 1 if single_target else N_TARGETS
    assert _load_struct(mat_file).n_targets.item() == n_targets
    _assert_predictions_match(model, x, mat_file)


def test_export_mlp_too_deep(data, tmp_path):
    hidden = (2,) * MLP_MAX_LAYERS
    model = MLPRegressor(hidden_layer_sizes=hidden, max_iter=2).fit(*data)
    with pytest.raises(ValueError, match="hidden layers"):
        export_matlab(model, tmp_path)


def test_export_unsupported_model(data, tmp_path):
    model = RandomForestRegressor(n_estimators=2).fit(*data)
    with pytest.raises(TypeError, match="RandomForestRegressor"):
        export_matlab(model, tmp_path)


def test_export_unsupported_scaler(data, tmp_path):
    steps = [("scaler", TimeSeriesStandardScaler()), ("model", LinearRegression())]
    model = Pipeline(steps).fit(*data)
    with pytest.raises(TypeError, match="TimeSeriesStandardScaler"):
        export_matlab(model, tmp_path)


def test_export_unfitted(tmp_path):
    with pytest.raises(ValueError, match="fitted"):
        export_matlab(LinearRegression(), tmp_path)
