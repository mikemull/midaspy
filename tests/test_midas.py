import datetime
import numpy as np
import pytest

from midas import adl, mix
from midas.adl import estimate, forecast, rolling, recursive, fixed_window
from midas.weights import polynomial_weights


def test_estimate(gdp_data, pay_data):

    y, yl, x, yf, ylf, xf = mix.mix_freq(gdp_data.gdp, pay_data.pay, 3, 1, 1,
                                         start_date=datetime.datetime(1985, 1, 1),
                                         end_date=datetime.datetime(2009, 1, 1))

    res = estimate(y, yl, x)

    fc = forecast(xf, ylf, res)

    print(fc)

    assert np.isclose(fc.loc['2011-04-01'].iloc[0], 1.336844, rtol=1e-6)


def test_estimate_betanz(gdp_data, pay_data):

    y, yl, x, yf, ylf, xf = mix.mix_freq(gdp_data.gdp, pay_data.pay, 3, 1, 1,
                                         start_date=datetime.datetime(1985, 1, 1),
                                         end_date=datetime.datetime(2009, 1, 1))

    res = estimate(y, yl, x, poly='beta_nz')

    fc = forecast(xf, ylf, res)

    print(fc)

    assert np.isclose(fc.loc['2011-04-01'].iloc[0], 1.336844, rtol=1e-6)


def test_estimate_expalmon(gdp_data, pay_data):

    y, yl, x, yf, ylf, xf = mix.mix_freq(gdp_data.gdp, pay_data.pay, 3, 1, 1,
                                         start_date=datetime.datetime(1985, 1, 1),
                                         end_date=datetime.datetime(2009, 1, 1))

    res = estimate(y, yl, x, poly='expalmon')

    fc = forecast(xf, ylf, res, poly='expalmon')

    print(fc)

    assert np.isclose(fc.loc['2011-04-01'].iloc[0], 1.306661, rtol=1e-6)


def test_fixed(gdp_data, pay_data):
    fc, rmse_fc = fixed_window(gdp_data.gdp, pay_data.pay,
                               start_date=datetime.datetime(1985,1,1),
                               end_date=datetime.datetime(2009,1,1),
                               xlag="3m",
                               ylag=1,
                               horizon=3)
    rmse_fc


def test_rolling(gdp_data, pay_data):

    rmse, yh_df = rolling(gdp_data.gdp, pay_data.pay, datetime.datetime(1985, 1, 1), None,
                          "3m", 1, 1)

    assert 0.6 < rmse < 0.7


def test_estimate_no_ylag(gdp_data, pay_data):

    y, yl, x, yf, ylf, xf = mix.mix_freq(gdp_data.gdp, pay_data.pay, 3, 0, 1,
                                         start_date=datetime.datetime(1985, 1, 1),
                                         end_date=datetime.datetime(2009, 1, 1))

    res = estimate(y, yl, x)

    # intercept, slope and two weight parameters, no y lag coefficients
    assert len(res.x) == 4

    fc = forecast(xf, ylf, res)

    a, b, theta1, theta2 = res.x
    xw, _ = polynomial_weights('beta').x_weighted(xf.values, [theta1, theta2])

    assert np.allclose(fc.yfh.values, a + b * xw)


@pytest.mark.parametrize("ylag", [2, 3])
def test_estimate_multiple_ylags(gdp_data, pay_data, ylag):

    y, yl, x, yf, ylf, xf = mix.mix_freq(gdp_data.gdp, pay_data.pay, 3, ylag, 1,
                                         start_date=datetime.datetime(1985, 1, 1),
                                         end_date=datetime.datetime(2009, 1, 1))

    res = estimate(y, yl, x)

    assert len(res.x) == 4 + ylag

    fc = forecast(xf, ylf, res)

    # Every y lag coefficient has to contribute to the forecast
    a, b, theta1, theta2 = res.x[:4]
    xw, _ = polynomial_weights('beta').x_weighted(xf.values, [theta1, theta2])
    expected = a + b * xw + ylf.values @ res.x[4:]

    assert np.allclose(fc.yfh.values, expected)


def test_forecast_ylag_mismatch(gdp_data, pay_data):

    y, yl, x, yf, ylf, xf = mix.mix_freq(gdp_data.gdp, pay_data.pay, 3, 2, 1,
                                         start_date=datetime.datetime(1985, 1, 1),
                                         end_date=datetime.datetime(2009, 1, 1))

    res = estimate(y, yl, x)

    with pytest.raises(ValueError, match="2 y lag"):
        forecast(xf, ylf.iloc[:, :1], res)


def test_fixed_multiple_ylags(gdp_data, pay_data):
    rmse_fc, fc = fixed_window(gdp_data.gdp, pay_data.pay,
                               start_date=datetime.datetime(1985, 1, 1),
                               end_date=datetime.datetime(2009, 1, 1),
                               xlag="3m",
                               ylag=2,
                               horizon=3)

    assert np.isfinite(rmse_fc)
    assert not fc.preds.isna().any()


@pytest.mark.parametrize("method", [rolling, recursive])
def test_poly_passed_through(gdp_data, pay_data, method, monkeypatch):
    seen = []

    def spy(poly):
        seen.append(poly)
        return polynomial_weights(poly)

    monkeypatch.setattr(adl, 'polynomial_weights', spy)

    method(gdp_data.gdp, pay_data.pay, datetime.datetime(1985, 1, 1), datetime.datetime(2009, 1, 1),
           "3m", 1, 1, poly='expalmon')

    assert seen
    assert set(seen) == {'expalmon'}
