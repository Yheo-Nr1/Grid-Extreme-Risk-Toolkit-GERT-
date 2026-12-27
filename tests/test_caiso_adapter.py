"""CAISO has no live feed: history is unsupported and current load is labelled an estimate."""
import asyncio
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from api.app import app
from api import routes
from db.connection import Base
from db.repository import PredictionRepository
from api.schemas import PredictionOut
from data.caiso import CAISOAdapter
from domain.types import RiskLevel

client = TestClient(app)


def test_historical_load_is_reported_as_not_implemented() -> None:
    end = datetime(2026, 1, 2)
    with pytest.raises(NotImplementedError, match="CAISO historical load"):
        asyncio.run(CAISOAdapter().fetch_historical_load("CAISO", end - timedelta(days=1), end))


def test_current_load_endpoint_labels_the_caiso_estimate() -> None:
    response = client.get("/load/current", params={"region": "CAISO"})

    assert response.status_code == 200
    assert response.json()["data_source"] == "estimated_fallback"


def test_prediction_labels_the_caiso_estimate() -> None:
    response = client.post(
        "/predict",
        json={
            "region": "CAISO",
            "date": datetime.now().isoformat(),
            "weather_features": {
                "temperature": 30.0,
                "wind_speed": 10.0,
                "solar_irradiance": 800.0,
            },
        },
    )

    assert response.status_code == 200
    diagnostics = response.json()["diagnostics"]
    assert "real_load_mw" in diagnostics
    assert diagnostics["load_data_source"] == "estimated_fallback"


def test_weather_fallback_is_labelled_as_estimated(monkeypatch) -> None:
    class FailingAdapter:
        async def fetch_weather(self, region):
            raise RuntimeError("offline")

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "current": {
                    "temperature_2m": 25,
                    "wind_speed_10m": 4,
                    "direct_normal_irradiance": 300,
                }
            }

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, *_args, **_kwargs):
            return Response()

    monkeypatch.setattr(routes, "get_data_adapter", lambda _region: FailingAdapter())
    monkeypatch.setattr(
        routes,
        "weather_cache",
        type("Cache", (), {"get": lambda *_: None, "set": lambda *_args, **_kwargs: None})(),
    )
    monkeypatch.setattr(routes.httpx, "AsyncClient", Client)

    response = client.get("/weather/live", params={"region": "CAISO"})

    assert response.status_code == 200
    assert response.json()["data_source"] == "estimated_fallback"


def test_prediction_history_preserves_the_saved_load_data_source() -> None:
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    try:
        with Session(engine) as session:
            record = PredictionRepository.create(
                db=session,
                prediction=PredictionOut(
                    timestamp=datetime(2026, 1, 2),
                    q50_load_mw=10,
                    q90_load_mw=20,
                    q95_load_mw=25,
                    q99_load_mw=30,
                    risk_level=RiskLevel.LOW,
                    risk_score=5,
                    diagnostics={"capacity_used": 100, "load_data_source": "estimated_fallback"},
                ),
                region="CAISO",
                request_date=datetime(2026, 1, 2),
            )
            history = PredictionRepository.get_latest(session, region="CAISO")
            assert record.data_source == "estimated_fallback"
            assert history[0].data_source == "estimated_fallback"
    finally:
        engine.dispose()
