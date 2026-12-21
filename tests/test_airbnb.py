import pickle
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from airbnb_api import create_app
from airbnb_pipeline import build_pipeline, read_listings, select_features


@pytest.fixture
def listings():
    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4],
        "snapshot_date": ["2026-03-16"] * 4,
        "latitude": [51.50, 51.51, 51.52, 51.53],
        "longitude": [-0.10, -0.11, -0.12, -0.13],
        "accommodates": [2, 4, 2, 4],
        "bathrooms": [1.0, 1.0, 1.0, 2.0],
        "bedrooms": [1.0, 2.0, np.nan, 3.0],
        "beds": [1, 2, 1, 3],
        "minimum_nights": [1, 2, 2, 3],
        "neighbourhood_cleansed": ["Camden", "Islington", "Camden", "Islington"],
        "property_type": ["Entire rental unit"] * 4,
        "room_type": ["Private room", "Entire home/apt", "Private room", "Entire home/apt"],
        "price": [90.0, 180.0, 110.0, 230.0],
    })


@pytest.fixture
def trained_pipeline(listings):
    features = select_features(listings)
    pipeline = build_pipeline(features, n_estimators=5, min_samples_leaf=1)
    return pipeline.fit(features, listings["price"])


@pytest.fixture
def saved_model(trained_pipeline, tmp_path):
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(trained_pipeline, file)
    return path


def test_read_and_prepare_listings(listings):
    body = BytesIO(listings.to_csv(index=False).encode())
    s3 = Mock()
    s3.get_object.return_value = {"Body": body}

    loaded = read_listings(s3, "test-bucket", "listings.csv")
    features = select_features(loaded)

    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="listings.csv")
    assert body.closed
    pd.testing.assert_frame_equal(loaded, listings)
    assert features.shape == (4, 10)
    assert features.columns.tolist() == listings.columns[2:-1].tolist()
    assert pd.isna(features.loc[2, "bedrooms"])


def test_pipeline_handles_missing_and_unknown_values(listings, trained_pipeline):
    sample = select_features(listings).iloc[:2].copy()
    sample.loc[0, "bedrooms"] = np.nan
    sample.loc[0, "room_type"] = "New room type"

    preprocessor = trained_pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out().tolist()
    transformed = preprocessor.transform(sample)
    predictions = trained_pipeline.predict(sample)

    bedroom_index = feature_names.index("numeric__bedrooms")
    assert transformed[0, bedroom_index] == 2.0
    assert predictions.shape == (len(sample),)
    assert np.isfinite(predictions).all()


def test_predictions_match_after_loading(listings, trained_pipeline, saved_model):
    with saved_model.open("rb") as file:
        restored = pickle.load(file)

    features = select_features(listings)
    np.testing.assert_allclose(restored.predict(features), trained_pipeline.predict(features))


def test_predict_api(listings, trained_pipeline, saved_model):
    features = select_features(listings).iloc[[2]].copy()
    features.loc[2, "room_type"] = np.nan
    payload = features.iloc[0].to_dict()
    payload["bedrooms"] = None
    payload["room_type"] = None

    with TestClient(create_app(saved_model)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"price_gbp": pytest.approx(trained_pipeline.predict(features)[0])}


def test_predict_api_rejects_missing_field(listings, saved_model):
    payload = select_features(listings).iloc[0].to_dict()
    del payload["room_type"]

    with TestClient(create_app(saved_model)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert any(error["loc"] == ["body", "room_type"] for error in response.json()["detail"])
