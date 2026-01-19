# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # MCGrad Core Algorithm Tutorial
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/facebookincubator/MCGrad/blob/main/tutorials/01_mcgrad_core.ipynb)
#
# This tutorial provides a comprehensive introduction to **MCGrad** (Multicalibration Gradient Boosting),
# a powerful algorithm for calibrating machine learning predictions across arbitrary population segments.
#
# We demonstrate MCGrad using data from the American Community Survey to predict a respondent's binary employment status. You'll see how a model can suffer from multicalibration error out of the box, and how MCGrad can fix it.
#
# ## Outline
#
# 1. **Setup** - Download the ACS employment dataset and train a logistic regression model
# 2. **Multicalibration** - Introduce multicalibration, how to measure it, and demonstrate that global calibration methods can fail to address it
# 3. **MCGrad Basics** - Fit MCGrad to fix multicalibration error
# 4. **Model Evaluation** - Use MCGrad's plotting and evaluation tools to compare base model, global calibration, and MCGrad
# 5. **Advanced Features** - Hyperparameter tuning, MCE metric details, and serialization for production use

# %% [markdown]
# ## 1. Setup
#
# * MCGrad must be installed. See the [installation guide](https://facebookincubator.github.io/MCGrad/) for instructions.
# * To keep this tutorial compact, helper functions are located in `helpers.py` in this directory.

# %%
# Setup for Colab
import sys
if 'google.colab' in sys.modules:
    # Install MCGrad
    # !pip install -q "MCGrad[tutorials] @ git+https://github.com/facebookincubator/MCGrad.git"
    # Download helper module
    # !wget -q https://raw.githubusercontent.com/facebookincubator/MCGrad/tutorial_notebooks/tutorials/helpers.py

# %%
import numpy as np
import pandas as pd
from sklearn import metrics as skmetrics
from sklearn.model_selection import train_test_split

from multicalibration import metrics, methods, plotting

from helpers import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    LABEL_COLUMN,
    NUMERICAL_COLUMNS,
    combine_segment_calibration_plots,
    configure_logging,
    create_logistic_pipeline,
    format_calibration_metrics_table,
    load_acs_employment_data,
    setup_plotting,
)

# %%
# Notebook setup
setup_plotting()
configure_logging()

# %% [markdown]
# ### Dataset and ML task
#
# We use a sample of the American Community Survey (ACS) dataset containing information on respondents' *employment status* (binary: employed/unemployed) along with sociodemographic features:
#
# | Column Name | Description |
# |-------------|-------------|
# | AGEP | Age of the individual (in years) |
# | SCHL | Educational attainment (ordinal code for highest level of schooling) |
# | MAR | Marital status |
# | RELP | Relationship to the household reference person |
# | DIS | Disability status indicator |
# | ESP | English-speaking ability (limited English proficiency indicator) |
# | CIT | Citizenship status |
# | MIG | Mobility status (whether the person lived in the same house 1 year ago) |
# | MIL | Military service status |
# | ANC | Ancestry (self-reported primary ancestry) |
# | NATIVITY | Nativity (U.S.-born vs foreign-born) |
# | DEAR | Hearing difficulty indicator |
# | DEYE | Vision difficulty indicator |
# | DREM | Cognitive difficulty indicator |
# | SEX | Sex |
# | RAC1P | Race (single-race category) |
# | **employment_label** | Employment status (binary target variable) |

# %%
employment_df = load_acs_employment_data(states=["TX", "MI", "PA"])
employment_df.head()

# %%
train_df, test_df = train_test_split(
    employment_df, test_size=0.30, random_state=42, stratify=employment_df[LABEL_COLUMN]
)

X_train = train_df.drop(columns=[LABEL_COLUMN])
y_train = train_df[LABEL_COLUMN].astype(int).to_numpy()

X_test = test_df.drop(columns=[LABEL_COLUMN])
y_test = test_df[LABEL_COLUMN].astype(int).to_numpy()

print(f"Train: {len(train_df)}, Valid: {len(valid_df)}, Test: {len(test_df)}")

# %% [markdown]
# ### Train the base model
#
# We train a logistic regression model using all features to predict employment status. The pipeline (defined in `helpers.py`) applies standard scaling to numerical features and one-hot encoding to categorical features.

# %%
logistic_pipeline = create_logistic_pipeline()
logistic_pipeline.fit(X_train, y_train)

# %% [markdown]
# ## 2. Multicalibration
#
# A model is *calibrated* if its predicted probabilities match observed frequencies—e.g., among all predictions of 70%, roughly 70% should be positive. We first evaluate the base model's predictive performance and calibration on the test set.

# %%
BASE_MODEL_PREDICTION_COLUMN = 'base_model_prediction'
test_df[BASE_MODEL_PREDICTION_COLUMN] = logistic_pipeline.predict_proba(test_df.drop(columns=[LABEL_COLUMN]))[:,1]
# We also produce a prediction for the training df so we can train the calibration algorithm later
train_df[BASE_MODEL_PREDICTION_COLUMN] = logistic_pipeline.predict_proba(train_df.drop(columns=[LABEL_COLUMN]))[:,1]

# %% [markdown]
# Let's first examine the model's predictive performance. We compute the area under the precision-recall curve (PRAUC), the area under the ROC curve (ROCAUC), and log-loss.

# %%
evaluation_metrics = {
    "PRAUC": skmetrics.average_precision_score,
    "ROCAUC": skmetrics.roc_auc_score,
    "log-loss": skmetrics.log_loss,
}

perf_metrics = {
    metric_name: metric_func(
        test_df[LABEL_COLUMN].values,
        test_df[BASE_MODEL_PREDICTION_COLUMN].values,
    )
    for metric_name, metric_func in evaluation_metrics.items()
}
pd.DataFrame.from_dict(perf_metrics, orient='index').rename(columns={0: 'base_model'}).round(3)

# %% [markdown]
# The base model shows strong discriminative performance (ROCAUC ≈ 0.88, PRAUC ≈ 0.82). Now let's assess calibration quality using `plot_global_calibration_curve`:

# %%
plotting.plot_global_calibration_curve(
    data=test_df,
    score_col=BASE_MODEL_PREDICTION_COLUMN,
    label_col=LABEL_COLUMN,
    num_bins=40,
).update_layout(title=f"Global Calibration Curve for {BASE_MODEL_PREDICTION_COLUMN}", width=700, height=500)

# %% [markdown]
# The light blue histogram shows the distribution of predicted scores. The calibration curve is computed by binning predictions and calculating the proportion of positive labels in each bin. A perfectly calibrated model produces points along the 45° diagonal. The 95% confidence intervals help distinguish statistically significant miscalibration from noise.
#
# Our logistic regression model shows decent global calibration, but some score ranges are significantly miscalibrated—the model systematically over- or under-predicts employment probability in certain regions.
#
# To quantify this, we use the **Expected Cumulative Calibration Error (ECCE)**, which doesn't rely on bin count and has well-understood statistical properties. See the [methodology documentation](https://facebookincubator.github.io/MCGrad/) for details.

# %%
mce_base_model = metrics.MulticalibrationError(
    df=test_df,
    label_column=LABEL_COLUMN,
    score_column=BASE_MODEL_PREDICTION_COLUMN,
    categorical_segment_columns=CATEGORICAL_COLUMNS + BINARY_COLUMNS,
    numerical_segment_columns=NUMERICAL_COLUMNS,
    max_depth=3,
    max_values_per_segment_feature=3,
    max_n_segments=1000,
)

# %% [markdown]
# The ECCE distribution under perfect calibration is known analytically, allowing us to compute a "sigma scale"—the number of standard deviations the observed error lies from zero. Values above 5σ rougly indicate significant miscalibration. We access these metrics via `global_ecce` and `global_ecce_sigma_scale`:

# %%
print(f"Global miscalibration of the base model:\nECCE: {mce_base_model.global_ecce:.2f}%, ({mce_base_model.global_ecce_sigma_scale:.2f} sigmas)")

# %% [markdown]
# The ECCE is 1.86% which corresponds to 8.7 sigmas. That is, there is a lot of statistical evidence of global miscalibration. The model's calibration can be improved!
#
# We can fix global miscalibration by applying an off-the-shelve calibration method such as Isotonic Regression. `mcgrad` provides several such methods in the `methods` module. Let's fit Isotonic Regression and see what it does to global calibration.

# %%
isotonic_regression = methods.IsotonicRegression().fit(
    train_df,
    BASE_MODEL_PREDICTION_COLUMN,
    LABEL_COLUMN,
)

# %%
IR_SCORE_COL = 'score_isotonic_regression'
test_df[IR_SCORE_COL] = isotonic_regression.predict(
    test_df,
    BASE_MODEL_PREDICTION_COLUMN,
)

# %%
plotting.plot_global_calibration_curve(
    data=test_df,
    score_col=IR_SCORE_COL,
    label_col=LABEL_COLUMN,
    num_bins=40,
).update_layout(title=f"Global Calibration Curve for Isotonic Regression", width=700, height=500)

# %% [markdown]
# It looks like the isotonic regression model fixed the global miscalibration in the base model successfully. There are only a few buckets that deviate significantly from the diagonal of perfect calibration (for 40 bins we expect 2 significant deviations at 95% confidence). Let's additionally check the ECCE metric:

# %%
mce_isotonic_regression = metrics.MulticalibrationError(
    df=test_df,
    label_column=LABEL_COLUMN,
    score_column=IR_SCORE_COL,
    categorical_segment_columns=CATEGORICAL_COLUMNS + BINARY_COLUMNS,
    numerical_segment_columns=NUMERICAL_COLUMNS,
    max_depth=3,
    max_values_per_segment_feature=3,
    max_n_segments=1000,
)

# %%
print(f"Global miscalibration of the base model after isotonic regression:\nECCE: {mce_isotonic_regression.global_ecce:.2f}%, ({mce_isotonic_regression.global_ecce_sigma_scale:.2f} sigmas)")

# %% [markdown]
# There's little evidence of global miscalibration remaining. The calibration error is greatly reduced, and the sigma scale suggests further improvement is unlikely with this dataset size. So we're done, right?
#
# Not quite. While the model is calibrated *on average*, let's check subsets of the data using `plot_calibration_curve_by_segment`. How well is the model calibrated for men vs. women?

# %%
plot_feature = "SEX"
plotting.plot_calibration_curve_by_segment(
    # Rename codes in place
    test_df.astype({plot_feature: 'object'}).replace({plot_feature: {1: 'male', 2: 'female'}}),
    group_var=plot_feature,
    score_col=IR_SCORE_COL,
    label_col=LABEL_COLUMN,
    n_cols=3,
).update_layout(
    title=f"Calibration curve for Isotonic Regression by {plot_feature}",
    width=2000,
    height=max(10.0, 500 * (np.ceil(len(test_df[plot_feature].unique()) / 3))),
)

# %% [markdown]
# Using the internals of the `MulticalibrationError` we can also compute the ECCE for these two segments:

# %%
_, segment_feature_values = mce_isotonic_regression.segments
sex_only_segments = segment_feature_values[segment_feature_values.segment_column == 'SEX'].iloc[:2]
male_segment_id = sex_only_segments[sex_only_segments.value == 1].idx_segment.values[0]
female_segment_id = sex_only_segments[sex_only_segments.value == 2].idx_segment.values[0]

# %%
male_subset_idxs = mce_isotonic_regression.segment_indices[male_segment_id]
female_subset_idxs = mce_isotonic_regression.segment_indices[female_segment_id]

# %%
print(f"Miscalibration of the base model after isotonic regression for **male** respondents:\nECCE: {mce_isotonic_regression.segment_ecces[male_segment_id]:.2f}%, ({mce_isotonic_regression.segment_ecces_sigma_scale[male_segment_id]:.2f} sigmas)")
print(f"Miscalibration of the base model after isotonic regression for **female** respondents:\nECCE: {mce_isotonic_regression.segment_ecces[female_segment_id]:.2f}%, ({mce_isotonic_regression.segment_ecces_sigma_scale[female_segment_id]:.2f} sigmas)")

# %% [markdown]
# There's still significant miscalibration when examining each sex separately. The errors are approximately symmetrical around the diagonal, canceling out at the global level.
#
# It's impractical to manually check every possible sub-segment—what about females under 35? Males with disabilities in California who served in the military?
#
# The **Multicalibration Error (MCE)** addresses this by computing the maximum ECCE across all segments. Let's compare the MCE for the base model and after isotonic regression:

# %%
print(f"MCE of the base model:\n{mce_base_model:.2f}")
print(f"MCE of the after isotonic regression:\n{mce_isotonic_regression:.2f}")

# %% [markdown]
# We can use the plotting function `plot_segment_calibration_errors` to visualize the ECCE for all segments. Let's look at the sigma scale ECCE for the base model and isotonic regression:

# %%
segment_ecce_plots = {}
segment_ecce_plots["base_model"] = plotting.plot_segment_calibration_errors(
    mce=mce_base_model, quantity="segment_ecces_sigma_scale"
).update_layout(width=700)
segment_ecce_plots["isotonic_regression"] = plotting.plot_segment_calibration_errors(
    mce=mce_isotonic_regression, quantity="segment_ecces_sigma_scale"
).update_layout(width=700)

combine_segment_calibration_plots(
    segment_plots=segment_ecce_plots,
    quantity="segment_ecces_sigma_scale",
).update_layout(height=700, width=1000)

# %% [markdown]
# Each dot in the figure represents a segment that can be formed from the available features. If you hover over a marker you see the value of each feature that defines the segment. The value `"_all_"` means that that feature is not used for this segment, i.e. all values of the feature are included.
#
# In this case, we see that the segment with the maximum value 36.7 sigmas for  the base model and 37.53 sigmas for isotonic regression is the segment where `"SEX==1"` and `"AGEP==1"`, i.e. male respondents in the 0.33rd to 0.66th quantile of the age distribution (it's a quantile bin because "AGEP" is a numerical feature which we split into three bins based on quantiles. See the constructor argument `max_values_per_segment_feature` in the `MulticalibrationError` class.
#
# Side note: We can also see the global calibration error by looking at the largest segment at the right end of the plot. That is, if the "global segment" has the largest miscalibration the MCE and the ECCE we computed above will be equivalent.
#
#
# **Takeaway**: We have seen that even if a model is almost perfectly calibrated at the global level, there can still be significant miscalibration - and therefore room for improvement of the model calibration - in subsets of the data distribution. In the next section we will learn how to correct these mistakes.

# %% [markdown]
# ## 3. MCGrad Basics

# %% [markdown]
# MCGrad is a gradient boosting method that detects and corrects miscalibration in data subsets. See the [methodology documentation](https://facebookincubator.github.io/MCGrad/) for algorithmic details.
#
# MCGrad requires specifying *segment features*—the features that can potentially define segments. For example, given features `sex`, `state`, and `age`, MCGrad can correct miscalibration for segments like "females in Pennsylvania over 30" as well as all other combinations.
#
# **Note**: Segment features are not explicit segment definitions; they're the building blocks from which segments are formed. MCGrad automatically considers all possible segments that can be constructed from the provided features.
#
# Segment features must be declared as numerical or categorical:

# %%
#Define calibration methods that you want to evaluate (from multicalibration/methods.py)
mcgrad = methods.MCGrad(
    save_training_performance=True,
    early_stopping_use_crossvalidation=True,
    # Slightly increasing learning rate and n_estimators from default to
    # speed up fitting for this demo
    lightgbm_params={'learning_rate': 0.1, 'n_estimators': 250},
)

# %%
mcgrad = mcgrad.fit(
    train_df,
    BASE_MODEL_PREDICTION_COLUMN,
    LABEL_COLUMN,
    categorical_feature_column_names=CATEGORICAL_COLUMNS + BINARY_COLUMNS,
    numerical_feature_column_names=NUMERICAL_COLUMNS,
)

# %% [markdown]
# MCGrad is an iterative method with integrated early stopping. We can inspect the training dynamics using `plot_learning_curve`:

# %%
plotting.plot_learning_curve(calibrators["MCGrad"], show_all=True).update_layout(width=700, height=500)

# %% [markdown]
# ## 4. Model Evaluation

# %% [markdown]
# The learning curve shows healthy training dynamics: both training and validation loss decrease monotonically until early stopping triggers when they diverge. We see significant log-loss improvement over the base model (first point in the curve).
#
# If MCGrad cannot improve over the base model, a built-in failsafe returns a "no-op predictor" that passes through the original predictions—useful in production pipelines with automatic retraining.
#
# Let's generate MCGrad predictions to evaluate performance:

# %%
# Produce calibrated scores for all methods
MCGRAD_SCORE_COLUMN = "score_mcgrad"
test_df[MCGRAD_SCORE_COLUMN] = mcgrad.predict(test_df, BASE_MODEL_PREDICTION_COLUMN, CATEGORICAL_COLUMNS + BINARY_COLUMNS, NUMERICAL_COLUMNS)

# %% [markdown]
# Now let's compute all metrics and generate plots to compare the three methods: base model, isotonic regression, and MCGrad.

# %%
# Now that we the model scores of all calibration methods in calibrated_scores, we can do various things for evaluation, e.g. calculating some ML metrics
evaluation_metrics = {
    "PRAUC": skmetrics.average_precision_score,
    "ROCAUC": skmetrics.roc_auc_score,
    "log_loss": skmetrics.log_loss,
}

perf_metrics = {}
segment_plots = {}
global_plots = {}
for score in [BASE_MODEL_PREDICTION_COLUMN, IR_SCORE_COL, MCGRAD_SCORE_COLUMN]:
    print(score)
    perf_metrics[score] = {
        metric_name: metric_func(
            test_df[LABEL_COLUMN].values,
            test_df[score].values,
        )
        for metric_name, metric_func in evaluation_metrics.items()
    }
    mce = metrics.MulticalibrationError(
        df=test_df,
        label_column=LABEL_COLUMN,
        score_column=score,
        categorical_segment_columns=CATEGORICAL_COLUMNS + BINARY_COLUMNS,
        numerical_segment_columns=NUMERICAL_COLUMNS,
        max_depth=3,
        max_values_per_segment_feature=3,
        max_n_segments=1000,
    )
    calibration_metrics[score] = {
        "ECCE": mce.global_ecce,
        "ECCE p-value": mce.global_ecce_p_value,
        "ECCE " + "\u03c3": mce.global_ecce_sigma_scale,
        "MCE": mce.mce,
        "MCE " + "\u03c3": mce.mce_sigma_scale,
        "MCE-MDE": mce.mde,
    }

    fig = plotting.plot_global_calibration_curve(
        data=test_df,
        score_col=score,
        label_col=LABEL_COLUMN,
        num_bins=40,
    ).update_layout(title=f"Global Calibration Curve for {score}", width=700)
    global_plots[score] = fig
    segment_plots[score] = plotting.plot_segment_calibration_errors(
        mce=mce, quantity="segment_ecces_sigma_scale"
    ).update_layout(width=700)

# %%
pd.DataFrame(perf_metrics).T.round(3)

# %% [markdown]
# MCGrad improved both discriminative performance (lower log-loss) and maintained ranking quality compared to the base model.

# %%
format_calibration_metrics_table(calibration_metrics).round(3)

# %% [markdown]
# MCGrad eliminated statistically significant multicalibration error! The MCE (maximum segment miscalibration) dropped more than eight-fold, reaching the minimum detectable threshold of ~5σ. Let's visualize the segment-wise errors:

# %%
combine_segment_calibration_plots(
    segment_plots=segment_plots,
    quantity="segment_ecces_sigma_scale",
).update_layout(height=700, width=1000)

# %% [markdown]
# We see that the ECCE-sigma of all segments is pushed below 5 sigmas.

# %% [markdown]
# ## 5. Advanced Features
#
# TBD
