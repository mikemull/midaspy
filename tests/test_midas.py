import datetime
import numpy as np

from midas import mix
from midas.adl import estimate, forecast, rolling, fixed_window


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


def test_estimate_no_xlag(gdp_data, pay_data):
    """With xlag=0 there is no high-frequency data, so the fit is a plain AR model"""

    y, yl, x, yf, ylf, xf = mix.mix_freq(gdp_data.gdp, pay_data.pay, 0, 1, 1,
                                         start_date=datetime.datetime(1985, 1, 1),
                                         end_date=datetime.datetime(2009, 1, 1))

    assert x.shape[1] == 0
    assert xf.shape[1] == 0

    # OLS fit of y on a constant and its own lag
    ar = np.linalg.lstsq(np.column_stack([np.ones(len(y)), yl.values]), y.values, rcond=None)[0]

    for poly in ['beta', 'beta_nz', 'expalmon']:
        res = estimate(y, yl, x, poly=poly)

        assert np.isclose(res.x[0], ar[0])
        assert np.isclose(res.x[1], 0.0)
        assert np.isclose(res.x[-1], ar[1])

        fc = forecast(xf, ylf, res, poly=poly)

        assert np.allclose(fc.yfh.values, ar[0] + ar[1] * ylf.values[:, 0])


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
