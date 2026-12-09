# Exporting models for MATLAB and Simulink

FOWT-ML can export a trained model's parameters to a `.mat` file, for running the
model in MATLAB. With the intention to use the exported model in Simulink and real-time machines.

!!! warning "Work in progress"
    The MATLAB functions that read the export and make predictions are not part
    of FOWT-ML yet. They will be added soon. The docs below should also not be considered complete.

<!-- TODO: update as the functions are added -->
!!! note "Supported models"
    So far the export supports linear models (`LinearRegression`,
    `RidgeRegression`, `LassoRegression`, `ElasticNetRegression`,
    `LeastAngleRegression`) and `MultilayerPerceptron` (up to 7 hidden layers),
    with or without scaled data.

## Exporting a model

From Python, export a fitted model with `export_matlab`:

```python
from fowt_ml import LinearModels
from fowt_ml.matlab_export import export_matlab

model = LinearModels("LinearRegression").use_scaled_data()
model.estimator.fit(X_train, Y_train)

mat_file = export_matlab(model.estimator, "my_model_matlab")
# writes my_model_matlab/my_model_matlab.mat
```

The export writes a folder holding the model's parameters in a `.mat` file, and a `README.md` file.

## What the export holds

<!-- TODO: update description of contents when load and predict functions are added -->

When loaded in MATLAB, the `.mat` file gives two variables: `fowt_info`, which
describes the model (its name and the FOWT-ML version used), and `fowt_model`,
which holds the model's trained values.

If the model was trained on scaled data, the scaling is saved with it. So the
model takes measurements in the same units and order as the training data, and
gives its predictions back in the units of the targets.