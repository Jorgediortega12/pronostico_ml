"""Fixtures del reentrenamiento: registry en carpeta temporal y serie sintética (sin BD)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from api.services import forecast_rfxgb as F
from api.services import model_registry as R
from api.services import retrain_service as svc

FAST_RF = dict(n_estimators=12, min_samples_leaf=8, max_features=0.5)


def synthetic_series(start="2016-01-01", months=100, seed=0, shift_at=None, shift=0.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=months, freq="MS")
    t = np.arange(len(idx))
    season = 0.06 * np.sin(2 * np.pi * (idx.month - 3) / 12)
    lab = np.array([F.calendar_counts(d.year, d.month)[1] for d in idx])
    lvl = np.where(t >= shift_at, shift, 0.0) if shift_at is not None else 0.0
    y = 5.0e8 * np.exp(0.004 * t + season + 0.004 * (lab - 20) + lvl + rng.normal(0, 0.01, len(idx)))
    return pd.Series(y, index=idx, name="demanda_kwh")


def make_dataset(series: pd.Series) -> svc.Dataset:
    return svc.Dataset(serie=series, reales=series.copy(), exclusions=[], division=None)


@pytest.fixture
def artifacts_dir(tmp_path, monkeypatch):
    d = tmp_path / "artifacts"
    monkeypatch.setenv(R.ENV_DIR, str(d))
    R._RESOLVE_CACHE.clear()
    return d


@pytest.fixture
def tenant_id():
    return R.tenant_id_from_url("postgresql+psycopg2://user:pass@db.example.com:5432/empresa_a")


@pytest.fixture
def registry(artifacts_dir, tenant_id):
    return R.TenantRegistry(tenant_id)


@pytest.fixture(scope="session")
def series():
    return synthetic_series()


@pytest.fixture
def ds(series):
    return make_dataset(series)


@pytest.fixture(autouse=True)
def _clean_active():
    svc._ACTIVE.clear()
    yield
    svc._ACTIVE.clear()


def write_stub(d, content="x"):
    (d / "model.joblib").write_text(content)
