from contextlib import closing

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def read_listings(s3, bucket, key):
    response = s3.get_object(Bucket=bucket, Key=key)
    with closing(response["Body"]) as body:
        return pd.read_csv(body)


def select_features(listings):
    return listings.drop(columns=["price", "listing_id", "snapshot_date"])


def build_pipeline(features, *, n_estimators=100, min_samples_leaf=5):
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.columns.difference(numeric_columns).tolist()

    category_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric_columns),
        ("categorical", category_steps, categorical_columns),
    ])

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])
