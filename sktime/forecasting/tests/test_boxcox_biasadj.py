"""Tests for BoxCoxBiasAdjustedForecaster."""

import numpy as np
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.boxcox_biasadj import BoxCoxBiasAdjustedForecaster
from sktime.forecasting.naive import NaiveForecaster


@pytest.mark.parametrize("coverage", [[0.9], [0.5, 0.9]])
def test_predict_interval_nonzero(coverage):
    """Test that predict_interval returns non-zero values.

    Regression test for a bug where _predict_interval used wrong
    MultiIndex level indices to locate coverage and lower/upper columns,
    causing the result to be all zeros.
    """
    y = load_airline()
    forecaster = BoxCoxBiasAdjustedForecaster(
        NaiveForecaster(strategy="last"), lambda_fixed=0.5
    )
    forecaster.fit(y, fh=[1, 2, 3])
    pred_int = forecaster.predict_interval(coverage=coverage)

    assert not (pred_int == 0).all().all(), (
        "predict_interval returned all zeros"
    )

    point = forecaster.predict()

    for cov in coverage:
        lower = pred_int.loc[:, (pred_int.columns.get_level_values(1) == cov) &
                             (pred_int.columns.get_level_values(2) == "lower")]
        upper = pred_int.loc[:, (pred_int.columns.get_level_values(1) == cov) &
                             (pred_int.columns.get_level_values(2) == "upper")]
        assert (lower.values.ravel() < point.values).all()
        assert (point.values < upper.values.ravel()).all()
        assert (lower.values > 0).all()
