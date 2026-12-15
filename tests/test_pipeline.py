from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.utils.validation import check_is_fitted
from fowt_ml.config import Config
from fowt_ml.pipeline import Pipeline
from fowt_ml.utils import load_model
from . import create_dummy_config
from . import create_dummy_mat_file

RNN_KWARGS = {
    "input_size": 3,
    "hidden_size": 5,
    "num_layers": 2,
    "output_size": 1,
    "max_epochs": 5,
}

# two instances of the same model, differing only in hidden size
SAME_INSTANCES = {
    "LinearRegression": {},
    "RNNRegressor_1": {**RNN_KWARGS, "hidden_size": 2},
    "RNNRegressor_2": RNN_KWARGS,
}

DEFAULT_MODELS = ["LinearRegression", "SklearnGPRegressor", "RNNRegressor"]


@pytest.fixture(name="config_file")
def fixture_config_file(tmp_path):
    config_file = tmp_path / "config.yaml"
    mat_file = tmp_path / "data.mat"
    create_dummy_config(config_file, mat_file)
    create_dummy_mat_file(mat_file)
    return config_file


@pytest.fixture(name="pipeline")
def fixture_pipeline(config_file, tmp_path):
    my_pipeline = Pipeline(config_file)
    my_pipeline.work_dir = tmp_path
    return my_pipeline


def _compare(pipeline, model_names=None, **kwargs):
    # set up the pipeline, optionally with only `model_names`, and compare models
    if model_names is not None:
        pipeline.model_names = model_names
    pipeline.setup(data="exp1")
    return pipeline.compare_models(**kwargs)


def _assert_compared(models, scores, model_names):
    assert isinstance(scores, pd.DataFrame)
    assert "r2" in scores
    assert "model_fit_time" in scores
    assert isinstance(models, dict)
    assert set(model_names) <= set(models)
    assert check_is_fitted(models["LinearRegression"]) is None
    # check sorting of scores
    assert scores["r2"].iloc[0] >= scores["r2"].iloc[1]


def _best_prediction(pipeline, models, scores):
    return models[scores.index[0]].predict(pipeline.X_test)


def _best_model_file(work_dir):
    # an ONNX export may sit alongside, so match the `save_model` suffixes only
    (path,) = (
        p
        for p in work_dir.glob("best_model.*")
        if p.suffix in {".skops", ".safetensors"}
    )
    return path


def _onnx_prediction(path, x):
    import onnxruntime as rt

    sess = rt.InferenceSession(path)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    return sess.run([output_name], {input_name: x})[0]


class TestPipelineInit:
    def test_init_config_file(self, pipeline):
        assert hasattr(pipeline, "predictors_labels")
        assert hasattr(pipeline, "target_labels")
        assert "LinearRegression" in pipeline.model_names

    def test_init_config_dict(self, config_file):
        my_pipeline = Pipeline(Config.from_yaml(config_file))

        assert hasattr(my_pipeline, "predictors_labels")
        assert hasattr(my_pipeline, "target_labels")
        assert "LinearRegression" in my_pipeline.model_names


class TestPipelineGetData:
    def test_get_data(self, pipeline):
        df = pipeline.get_data("exp1")
        assert df.shape == (50, 5)


class TestPipelineSplit:
    @pytest.fixture(name="pipeline_with_data")
    def fixture_pipeline_with_data(self, pipeline):
        df = pipeline.get_data("exp1")
        pipeline.X_data = df[pipeline.predictors_labels]
        pipeline.Y_data = df[pipeline.target_labels]
        return pipeline

    def test_train_test_split_default(self, pipeline_with_data):
        results = pipeline_with_data.train_test_split()
        assert len(results) == 4

        # X_train and Y_train have same number of samples
        assert results[0].shape[0] == results[2].shape[0]

        # X_test and Y_test have same number of samples
        assert results[1].shape[0] == results[3].shape[0]

        # X_train and X_test have same number of features
        assert results[0].shape[1] == results[1].shape[1]

    def test_train_test_split_kwargs(self, pipeline_with_data):
        results = pipeline_with_data.train_test_split(**{"train_size": 0.2})
        assert len(results) == 4

        n_samples = pipeline_with_data.X_data.shape[0]
        assert results[0].shape[0] == 0.2 * n_samples
        assert results[1].shape[0] == 0.8 * n_samples


class TestPipelineSetup:
    @staticmethod
    def _assert_set_up(pipeline):
        for attr in ["X_data", "Y_data", "X_train", "X_test", "Y_train", "Y_test"]:
            assert hasattr(pipeline, attr)
        assert hasattr(pipeline, "model_instances")

    def test_setup_str(self, pipeline):
        pipeline.setup(data="exp1")
        self._assert_set_up(pipeline)

        # check working directory set
        assert pipeline.work_dir.exists()

    def test_setup_mlflow(self, pipeline, tmp_path):
        pipeline.log_experiment = True
        pipeline.setup(data="exp1")

        # check mlflow db created
        assert Path(tmp_path / "mlflow.db").exists()

    def test_setup_df(self, pipeline):
        pipeline.setup(pipeline.get_data("exp1"))
        self._assert_set_up(pipeline)

    def test_setup_segment_with_segments(self, pipeline):
        pipeline.data_segmentation_kwargs = {"sequence_length": 2}
        pipeline.setup(data="exp1")
        assert pipeline.X_train_segments.ndim == 3
        assert len(pipeline.X_train_segments) == len(pipeline.Y_train_segments)
        assert pipeline.X_test_segments.ndim == 3
        assert len(pipeline.X_test_segments) == len(pipeline.Y_test_segments)

    def test_setup_segment_with_segments_no_rnn(self, pipeline):
        pipeline.data_segmentation_kwargs = {"sequence_length": 2}
        pipeline.model_names = {"LinearRegression": {}}
        with pytest.raises(
            ValueError,
            match="Timeseries segmentation is only applicable for RNN models.",
        ):
            pipeline.setup(data="exp1")

    def test_setup_with_different_models(self, config_file):
        # check config
        cfg = Config.from_yaml(config_file)
        cfg["ml_setup"]["model_names"] = SAME_INSTANCES

        # test setup
        my_pipeline = Pipeline(cfg)
        my_pipeline.setup(data="exp1")
        assert "RNNRegressor_1" in my_pipeline.model_instances
        assert "RNNRegressor_2" in my_pipeline.model_instances

        params_1 = my_pipeline.model_instances["RNNRegressor_1"].estimator.get_params()
        params_2 = my_pipeline.model_instances["RNNRegressor_2"].estimator.get_params()

        assert params_1["module__hidden_size"] == 2
        assert params_2["module__hidden_size"] == 5


class TestPipelineCompare:
    def test_compare_models_default(self, pipeline, tmp_path):
        models, scores = _compare(pipeline)
        _assert_compared(models, scores, DEFAULT_MODELS)
        assert Path(tmp_path / "grid_scores.csv").exists()

        # best model is saved in the format of its model family, and loads back
        assert check_is_fitted(load_model(_best_model_file(tmp_path))) is None

    def test_compare_models_same_instances(self, pipeline):
        models, _ = _compare(pipeline, SAME_INSTANCES)
        assert set(SAME_INSTANCES) <= set(models)

    @pytest.mark.parametrize("cross_validation", [False, True], ids=["test", "cv"])
    @pytest.mark.parametrize("sort", ["model_fit_time", "model_predict_time"])
    def test_compare_models_sort(self, pipeline, sort, cross_validation):
        _, scores = _compare(pipeline, sort=sort, cross_validation=cross_validation)
        assert scores[sort].iloc[0] <= scores[sort].iloc[1]

    def test_compare_models_onnx(self, pipeline, tmp_path):
        # ONNX does not support TransformedTargetRegressor
        pipeline.scale_data = False
        models, scores = _compare(pipeline, {"LinearRegression": {}})

        expected_pred = _best_prediction(pipeline, models, scores)
        actual_pred = _onnx_prediction(tmp_path / "best_model.onnx", pipeline.X_test)
        np.testing.assert_allclose(expected_pred, actual_pred, rtol=1e-5)

    def test_compare_models_onnx_non_sklearn_model(self, pipeline, tmp_path):
        # ONNX does not support TransformedTargetRegressor
        pipeline.scale_data = False
        models, scores = _compare(pipeline, {"RNNRegressor": RNN_KWARGS})

        expected_pred = _best_prediction(pipeline, models, scores)
        actual_pred = _onnx_prediction(tmp_path / "best_model.onnx", pipeline.X_test)
        np.testing.assert_allclose(expected_pred, actual_pred, rtol=1e-3)

    @pytest.mark.parametrize(
        ("model_names", "file_name"),
        [
            ({"LinearRegression": {}}, "best_model.skops"),
            (
                {
                    "SklearnGPRegressor": {
                        "inducing_points": 50,
                        "num_latents": 3,
                        "num_tasks": 1,
                        "num_training_samples": 1000,
                    },
                },
                "best_model.safetensors",
            ),
        ],
        ids=["sklearn", "torch"],
    )
    def test_compare_models_save_best(self, pipeline, tmp_path, model_names, file_name):
        models, scores = _compare(pipeline, model_names)

        expected_pred = _best_prediction(pipeline, models, scores)
        actual_pred = load_model(tmp_path / file_name).predict(pipeline.X_test)
        np.testing.assert_allclose(expected_pred, actual_pred, rtol=1e-5)

    def test_compare_models_save_best_unsupported(
        self, pipeline, tmp_path, caplog, monkeypatch
    ):
        # simulate a model that can't be saved, e.g. one holding a custom function
        def _refuse(*args, **kwargs):
            raise TypeError("not trusted")

        monkeypatch.setattr("fowt_ml.pipeline.save_model", _refuse)
        models, scores = _compare(pipeline, {"LinearRegression": {}})

        # the run still returns its results, with a warning instead of a file
        assert check_is_fitted(models["LinearRegression"]) is None
        assert not scores.empty
        assert "Best model LinearRegression was not saved" in caplog.text
        assert not list(tmp_path.glob("best_model.*"))

    def test_compare_models_cv(self, pipeline, tmp_path):
        # TODO: when SklearnGPRegressor is refactored, it can be added back
        model_names = {"LinearRegression": {}, "RNNRegressor": RNN_KWARGS}
        models, scores = _compare(pipeline, model_names, cross_validation=True)
        _assert_compared(models, scores, model_names)
        assert Path(tmp_path / "grid_scores.csv").exists()
        assert check_is_fitted(load_model(_best_model_file(tmp_path))) is None

    def test_compare_models_segments(self, pipeline, tmp_path):
        pipeline.data_segmentation_kwargs = {"sequence_length": 3}
        models, scores = _compare(pipeline)
        _assert_compared(models, scores, DEFAULT_MODELS)
        assert Path(tmp_path / "grid_scores.csv").exists()

        # best model is saved in the format of its model family, and loads back
        assert check_is_fitted(load_model(_best_model_file(tmp_path))) is None

    def test_compare_models_segments_cv(self, pipeline):
        pipeline.data_segmentation_kwargs = {"sequence_length": 3}
        pipeline.save_grid_scores = False
        pipeline.save_best_model = False
        models, scores = _compare(pipeline, cross_validation=True)
        _assert_compared(models, scores, DEFAULT_MODELS)
