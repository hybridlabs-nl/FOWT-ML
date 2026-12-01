import logging
from pathlib import Path
import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from sklearn.utils.validation import check_is_fitted
from fowt_ml.config import Config
from fowt_ml.pipeline import SKOPS_TRUSTED_TYPES
from fowt_ml.pipeline import Pipeline
from . import create_dummy_config
from . import create_dummy_mat_file


@pytest.fixture
def mlflow_caplog(caplog):
    """Capture mlflow's log records, which don't propagate to the root logger."""
    mlflow_logger = logging.getLogger("mlflow")
    mlflow_logger.addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        mlflow_logger.removeHandler(caplog.handler)


class TestPipelineInit:
    def test_init_config_file(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)

        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path

        assert hasattr(my_pipeline, "predictors_labels")
        assert hasattr(my_pipeline, "target_labels")
        assert "LinearRegression" in my_pipeline.model_names

    def test_init_config_dict(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        cfg = Config.from_yaml(config_file)

        my_pipeline = Pipeline(cfg)

        assert hasattr(my_pipeline, "predictors_labels")
        assert hasattr(my_pipeline, "target_labels")
        assert "LinearRegression" in my_pipeline.model_names


class TestPipelineGetData:
    def test_get_data(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test get_data
        my_pipeline = Pipeline(config_file)
        df = my_pipeline.get_data("exp1")
        assert df.shape == (50, 5)


class TestPipelineSplit:
    def test_train_test_split_default(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test train_test_split
        my_pipeline = Pipeline(config_file)

        df = my_pipeline.get_data("exp1")
        my_pipeline.X_data = df[my_pipeline.predictors_labels]
        my_pipeline.Y_data = df[my_pipeline.target_labels]
        results = my_pipeline.train_test_split()
        assert len(results) == 4

        # X_train and Y_train have same number of samples
        assert results[0].shape[0] == results[2].shape[0]

        # X_test and Y_test have same number of samples
        assert results[1].shape[0] == results[3].shape[0]

        # X_train and X_test have same number of features
        assert results[0].shape[1] == results[1].shape[1]

    def test_train_test_split_kwargs(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test train_test_split
        my_pipeline = Pipeline(config_file)

        df = my_pipeline.get_data("exp1")
        my_pipeline.X_data = df[my_pipeline.predictors_labels]
        my_pipeline.Y_data = df[my_pipeline.target_labels]
        results = my_pipeline.train_test_split(**{"train_size": 0.2})
        assert len(results) == 4

        # train size is 0.2
        assert results[0].shape[0] == 0.2 * my_pipeline.X_data.shape[0]

        # test size is 0.8
        assert results[1].shape[0] == 0.8 * my_pipeline.X_data.shape[0]


class TestPipelineSetup:
    def test_setup_str(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.setup(data="exp1")
        assert hasattr(my_pipeline, "X_data")
        assert hasattr(my_pipeline, "Y_data")
        assert hasattr(my_pipeline, "X_train")
        assert hasattr(my_pipeline, "X_test")
        assert hasattr(my_pipeline, "Y_train")
        assert hasattr(my_pipeline, "Y_test")
        assert hasattr(my_pipeline, "model_instances")

        # check working directory set
        assert my_pipeline.work_dir.exists()

    def test_setup_mlflow(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.log_experiment = True
        my_pipeline.setup(data="exp1")

        # check mlflow db created
        assert Path(tmp_path / "mlflow.db").exists()

    def test_setup_df(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        df = my_pipeline.get_data("exp1")
        my_pipeline.setup(df)
        assert hasattr(my_pipeline, "X_data")
        assert hasattr(my_pipeline, "Y_data")
        assert hasattr(my_pipeline, "X_train")
        assert hasattr(my_pipeline, "X_test")
        assert hasattr(my_pipeline, "Y_train")
        assert hasattr(my_pipeline, "Y_test")
        assert hasattr(my_pipeline, "model_instances")

    def test_setup_segment_with_segments(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.data_segmentation_kwargs = {"sequence_length": 2}
        my_pipeline.work_dir = tmp_path
        my_pipeline.setup(data="exp1")
        assert my_pipeline.X_train_segments.ndim == 3
        assert len(my_pipeline.X_train_segments) == len(my_pipeline.Y_train_segments)
        assert my_pipeline.X_test_segments.ndim == 3
        assert len(my_pipeline.X_test_segments) == len(my_pipeline.Y_test_segments)

    def test_setup_segment_with_segments_no_rnn(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.data_segmentation_kwargs = {"sequence_length": 2}
        my_pipeline.model_names = {"LinearRegression": {}}
        my_pipeline.work_dir = tmp_path
        with pytest.raises(
            ValueError,
            match="Timeseries segmentation is only applicable for RNN models.",
        ):
            my_pipeline.setup(data="exp1")

    def test_setup_with_different_models(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # check config
        cfg = Config.from_yaml(config_file)
        cfg["ml_setup"]["model_names"] = {
            "LinearRegression": {},
            "RNNRegressor_1": {
                "input_size": 3,
                "hidden_size": 2,
                "num_layers": 2,
                "output_size": 1,
                "max_epochs": 5,
            },
            "RNNRegressor_2": {
                "input_size": 3,
                "hidden_size": 5,
                "num_layers": 2,
                "output_size": 1,
                "max_epochs": 5,
            },
        }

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
    def test_compare_models_default(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_mat_file(mat_file)
        create_dummy_config(config_file, mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.setup(data="exp1")
        models, scores = my_pipeline.compare_models()
        assert isinstance(scores, pd.DataFrame)
        assert "r2" in scores
        assert "model_fit_time" in scores
        assert isinstance(models, dict)
        assert "LinearRegression" in models
        assert "SklearnGPRegressor" in models
        assert "RNNRegressor" in models
        # check model is fitted
        assert check_is_fitted(models["LinearRegression"]) is None
        assert Path(tmp_path / "grid_scores.csv").exists()

        # scale_data is true in config, so joblib model should exist
        assert Path(tmp_path / "best_model.joblib").exists()
        # check sorting of scores
        assert scores["r2"].iloc[0] >= scores["r2"].iloc[1]

    @pytest.mark.parametrize(
        ("model_name", "kwargs", "uses_skops"),
        [
            ("LinearRegression", {}, True),
            ("RandomForest", {"n_estimators": 5}, True),
            ("ExtraTrees", {"n_estimators": 5}, True),
            ("XGBoostRegression", {"n_estimators": 5}, True),
            ("MultilayerPerceptron", {"max_iter": 5}, True),
            (
                "LSTMRegressor",
                {
                    "input_size": 3,
                    "hidden_size": 5,
                    "num_layers": 1,
                    "output_size": 1,
                    "max_epochs": 2,
                },
                False,
            ),
            (
                "SklearnGPRegressor",
                {
                    "inducing_points": 10,
                    "num_latents": 1,
                    "num_tasks": 1,
                    "num_training_samples": 1000,
                    "max_epochs": 2,
                },
                False,
            ),
        ],
    )
    def test_compare_models_log_experiment(
        self, tmp_path, mlflow_caplog, model_name, kwargs, uses_skops
    ):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.log_experiment = True
        my_pipeline.save_best_model = False
        my_pipeline.model_names = {model_name: kwargs}
        my_pipeline.setup(data="exp1")
        models, _ = my_pipeline.compare_models()

        # check one run per model logged to mlflow
        runs = mlflow.search_runs(experiment_ids=[my_pipeline.experiment_id])
        assert len(runs) == len(models)

        # check mlflow artifacts are written to the work directory
        assert Path(tmp_path / "mlruns").exists()

        # check the logged model reloads and predicts like the in-memory one
        (logged_model,) = mlflow.search_logged_models(
            experiment_ids=[my_pipeline.experiment_id], output_format="list"
        )
        loaded = mlflow.pyfunc.load_model(logged_model.model_uri)
        expected = models[model_name].predict(my_pipeline.X_test)
        actual = np.asarray(loaded.predict(my_pipeline.X_test)).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_compare_models_log_experiment_untrusted_type(self, tmp_path, monkeypatch):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # drop the tree type that RandomForest needs from the allow-list
        monkeypatch.setattr(
            "fowt_ml.pipeline.SKOPS_TRUSTED_TYPES",
            [t for t in SKOPS_TRUSTED_TYPES if t != "sklearn.tree._tree.Tree"],
        )

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.log_experiment = True
        my_pipeline.save_best_model = False
        my_pipeline.model_names = {"RandomForest": {"n_estimators": 5}}
        my_pipeline.setup(data="exp1")

        with pytest.raises(MlflowException, match="untrusted types.*_tree.Tree"):
            my_pipeline.compare_models()

    def test_compare_models_same_instances(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_mat_file(mat_file)
        create_dummy_config(config_file, mat_file)

        # check config
        cfg = Config.from_yaml(config_file)
        cfg["ml_setup"]["model_names"] = {
            "LinearRegression": {},
            "RNNRegressor_1": {
                "input_size": 3,
                "hidden_size": 2,
                "num_layers": 2,
                "output_size": 1,
                "max_epochs": 5,
            },
            "RNNRegressor_2": {
                "input_size": 3,
                "hidden_size": 5,
                "num_layers": 2,
                "output_size": 1,
                "max_epochs": 5,
            },
        }

        # test setup
        my_pipeline = Pipeline(cfg)
        my_pipeline.work_dir = tmp_path
        my_pipeline.setup(data="exp1")
        models, _ = my_pipeline.compare_models()

        assert "LinearRegression" in models
        assert "RNNRegressor_1" in models
        assert "RNNRegressor_2" in models

    def test_compare_models_sort(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.setup(data="exp1")

        _, scores = my_pipeline.compare_models(sort="model_fit_time")
        assert scores["model_fit_time"].iloc[0] <= scores["model_fit_time"].iloc[1]

        _, scores = my_pipeline.compare_models(sort="model_predict_time")
        assert (
            scores["model_predict_time"].iloc[0] <= scores["model_predict_time"].iloc[1]
        )

    def test_compare_models_sort_cv(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.setup(data="exp1")

        _, scores = my_pipeline.compare_models(
            sort="model_fit_time", cross_validation=True
        )
        assert scores["model_fit_time"].iloc[0] <= scores["model_fit_time"].iloc[1]

        _, scores = my_pipeline.compare_models(
            sort="model_predict_time", cross_validation=True
        )
        assert (
            scores["model_predict_time"].iloc[0] <= scores["model_predict_time"].iloc[1]
        )

    def test_compare_models_onnx(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path

        # ONNX does not support TransformedTargetRegressor
        my_pipeline.scale_data = False
        my_pipeline.model_names = {
            "LinearRegression": {},
        }  # choose one model to control the test
        my_pipeline.setup(data="exp1")
        model, scores = my_pipeline.compare_models()
        best_model_name = scores.index[0]
        fitted_model = model[best_model_name]

        expected_pred = fitted_model.predict(my_pipeline.X_test)

        # read the onnx model
        import onnxruntime as rt

        sess = rt.InferenceSession(tmp_path / "best_model.onnx")
        input_name = sess.get_inputs()[0].name
        output_name = sess.get_outputs()[0].name
        actual_pred = sess.run([output_name], {input_name: my_pipeline.X_test})[0]

        np.testing.assert_allclose(expected_pred, actual_pred, rtol=1e-5)

    def test_compare_models_onnx_non_sklearn_model(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path

        # ONNX does not support TransformedTargetRegressor
        my_pipeline.scale_data = False
        my_pipeline.model_names = {
            "RNNRegressor": {
                "input_size": 3,
                "hidden_size": 5,
                "num_layers": 2,
                "output_size": 1,
                "max_epochs": 5,
            },
        }  # choose one model to control the test

        my_pipeline.setup(data="exp1")
        model, scores = my_pipeline.compare_models()
        best_model_name = scores.index[0]
        fitted_model = model[best_model_name]

        expected_pred = fitted_model.predict(my_pipeline.X_test)

        # read the onnx model
        import onnxruntime as rt

        sess = rt.InferenceSession(tmp_path / "best_model.onnx")
        input_name = sess.get_inputs()[0].name
        output_name = sess.get_outputs()[0].name
        actual_pred = sess.run([output_name], {input_name: my_pipeline.X_test})[0]

        np.testing.assert_allclose(expected_pred, actual_pred, rtol=1e-3)

    def test_compare_models_joblib(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.model_names = {
            "LinearRegression": {},
        }  # choose one model to control the test
        my_pipeline.setup(data="exp1")
        model, scores = my_pipeline.compare_models()
        best_model_name = scores.index[0]
        fitted_model = model[best_model_name]

        expected_pred = fitted_model.predict(my_pipeline.X_test)

        # read the joblib model
        loaded_model = joblib.load(tmp_path / "best_model.joblib")
        actual_pred = loaded_model.predict(my_pipeline.X_test)

        np.testing.assert_allclose(expected_pred, actual_pred, rtol=1e-5)

    def test_compare_models_joblib_non_sklearn_model(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.model_names = {
            "SklearnGPRegressor": {
                "inducing_points": 50,
                "num_latents": 3,
                "num_tasks": 1,
                "num_training_samples": 1000,
            },
        }  # choose one model to control the test
        my_pipeline.setup(data="exp1")
        model, scores = my_pipeline.compare_models()
        best_model_name = scores.index[0]
        fitted_model = model[best_model_name]
        expected_pred = fitted_model.predict(my_pipeline.X_test)

        # read the joblib model
        loaded_model = joblib.load(tmp_path / "best_model.joblib")
        actual_pred = loaded_model.predict(my_pipeline.X_test)

        np.testing.assert_allclose(expected_pred, actual_pred, rtol=1e-5)

    def test_compare_models_cv(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        # TODO: when SklearnGPRegressor is refactored, it can be added back
        my_pipeline.model_names = {
            "LinearRegression": {},
            "RNNRegressor": {
                "input_size": 3,
                "hidden_size": 5,
                "num_layers": 2,
                "output_size": 1,
                "max_epochs": 5,
            },
        }  # choose one model to control the test
        my_pipeline.work_dir = tmp_path
        my_pipeline.setup(data="exp1")
        models, scores = my_pipeline.compare_models(cross_validation=True)
        assert isinstance(scores, pd.DataFrame)
        assert "r2" in scores
        assert "model_fit_time" in scores
        assert isinstance(models, dict)
        assert "LinearRegression" in models
        assert "RNNRegressor" in models
        # check model is fitted
        assert check_is_fitted(models["LinearRegression"]) is None
        assert Path(tmp_path / "grid_scores.csv").exists()
        assert Path(tmp_path / "best_model.joblib").exists()
        # check sorting of scores
        assert scores["r2"].iloc[0] >= scores["r2"].iloc[1]

    def test_compare_models_segments(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.data_segmentation_kwargs = {"sequence_length": 3}
        my_pipeline.setup(data="exp1")
        models, scores = my_pipeline.compare_models()
        assert isinstance(scores, pd.DataFrame)
        assert "r2" in scores
        assert "model_fit_time" in scores
        assert isinstance(models, dict)
        assert "LinearRegression" in models
        assert "SklearnGPRegressor" in models
        assert "RNNRegressor" in models
        # check model is fitted
        assert check_is_fitted(models["LinearRegression"]) is None
        assert Path(tmp_path / "grid_scores.csv").exists()

        # scale_data is true in config, so joblib model should exist
        assert Path(tmp_path / "best_model.joblib").exists()
        # check sorting of scores
        assert scores["r2"].iloc[0] >= scores["r2"].iloc[1]

    def test_compare_models_segments_cv(self, tmp_path):
        # create dummy files
        config_file = tmp_path / "config.yaml"
        mat_file = tmp_path / "data.mat"
        create_dummy_config(config_file, mat_file)
        create_dummy_mat_file(mat_file)

        # test setup
        my_pipeline = Pipeline(config_file)
        my_pipeline.work_dir = tmp_path
        my_pipeline.data_segmentation_kwargs = {"sequence_length": 3}
        my_pipeline.save_grid_scores = False
        my_pipeline.save_best_model = False
        my_pipeline.setup(data="exp1")
        models, scores = my_pipeline.compare_models(cross_validation=True)
        assert isinstance(scores, pd.DataFrame)
        assert "r2" in scores
        assert "model_fit_time" in scores
        assert isinstance(models, dict)
        assert "LinearRegression" in models
        assert "SklearnGPRegressor" in models
        assert "RNNRegressor" in models
        # check model is fitted
        assert check_is_fitted(models["LinearRegression"]) is None
        # check sorting of scores
        assert scores["r2"].iloc[0] >= scores["r2"].iloc[1]
