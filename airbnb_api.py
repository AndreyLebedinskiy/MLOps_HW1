import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, FiniteFloat


class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latitude: FiniteFloat | None
    longitude: FiniteFloat | None
    accommodates: FiniteFloat | None
    bathrooms: FiniteFloat | None
    bedrooms: FiniteFloat | None
    beds: FiniteFloat | None
    minimum_nights: FiniteFloat | None
    neighbourhood_cleansed: str | None
    property_type: str | None
    room_type: str | None


class PricePrediction(BaseModel):
    price_gbp: float


def create_app(model_path: Path) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with model_path.open("rb") as file:
            app.state.model = pickle.load(file)
        yield

    app = FastAPI(title="Airbnb price API", lifespan=lifespan)

    @app.post("/predict", response_model=PricePrediction)
    def predict(listing: ListingInput, request: Request):
        model = request.app.state.model
        features = pd.DataFrame([listing.model_dump()], columns=model.feature_names_in_)
        features = features.fillna(np.nan)
        price = float(model.predict(features)[0])
        return PricePrediction(price_gbp=price)

    return app


app = create_app(Path(os.getenv("MODEL_PATH", "model.pkl")))
