import numpy as np
import rasterio
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import os
import glob
import warnings

warnings.filterwarnings('ignore')


class LandsatProcessor:

    def __init__(self, base_paths, years):
        self.base_paths = base_paths
        self.years = years
        self.images_data = []
        self.ndvi_maps = []
        self.ndbi_maps = []

    def load_landsat_bands(self, base_path):

        try:
            red_path = None
            nir_path = None
            swir_path = None

            if os.path.isdir(base_path):
                for file in os.listdir(base_path):
                    f = file.lower()
                    if 'sr_band3' in f or '_b3.' in f:
                        red_path = os.path.join(base_path, file)
                    elif 'sr_band4' in f or '_b4.' in f:
                        nir_path = os.path.join(base_path, file)
                    elif 'sr_band5' in f or '_b5.' in f:
                        swir_path = os.path.join(base_path, file)

            if red_path is None or nir_path is None or swir_path is None:
                tif_files = glob.glob(os.path.join(base_path, "*.tif"))
                tif_files += glob.glob(os.path.join(base_path, "*.TIF"))
                tif_files.sort()
                if len(tif_files) >= 5:
                    red_path = tif_files[2]
                    nir_path = tif_files[3]
                    swir_path = tif_files[4]

            if red_path is None or nir_path is None or swir_path is None:
                print("could not find all bands in:", base_path)
                return None, None, None

            print("loading bands:")
            print(" red:", os.path.basename(red_path))
            print(" nir:", os.path.basename(nir_path))
            print(" swir:", os.path.basename(swir_path))

            with rasterio.open(red_path) as r:
                red = r.read(1).astype(float)

            with rasterio.open(nir_path) as n:
                nir = n.read(1).astype(float)

            with rasterio.open(swir_path) as s:
                swir = s.read(1).astype(float)

            red = red * 0.0000275 - 0.2
            nir = nir * 0.0000275 - 0.2
            swir = swir * 0.0000275 - 0.2

            red = np.clip(red, -1, 1)
            nir = np.clip(nir, -1, 1)
            swir = np.clip(swir, -1, 1)

            return red, nir, swir

        except Exception as e:
            print("error loading bands:", e)
            return None, None, None

    def calculate_ndvi(self, red, nir):
        denom = nir + red
        denom = np.where(denom == 0, 0.0001, denom)
        ndvi = (nir - red) / denom
        return np.clip(ndvi, -1, 1)

    def calculate_ndbi(self, nir, swir):
        denom = swir + nir
        denom = np.where(denom == 0, 0.0001, denom)
        ndbi = (swir - nir) / denom
        return np.clip(ndbi, -1, 1)

    def process_all_images(self):
        print("processing landsat images...")

        for i in range(len(self.base_paths)):
            print("image", i + 1, "year", self.years[i])

            red, nir, swir = self.load_landsat_bands(self.base_paths[i])

            if red is None:
                print("skipping image")
                continue

            ndvi = self.calculate_ndvi(red, nir)
            ndbi = self.calculate_ndbi(nir, swir)

            print(" ndvi mean:", np.nanmean(ndvi))
            print(" ndbi mean:", np.nanmean(ndbi))

            self.images_data.append({
                "year": self.years[i],
                "red": red,
                "nir": nir,
                "swir": swir
            })

            self.ndvi_maps.append(ndvi)
            self.ndbi_maps.append(ndbi)

        print("done processing images")
        return self.ndvi_maps, self.ndbi_maps


class UrbanSprawlPredictor:

    def __init__(self, ndvi_maps, ndbi_maps, years):
        self.ndvi_maps = ndvi_maps
        self.ndbi_maps = ndbi_maps
        self.years = years
        self.model = None
        self.predictions = None

    def prepare_training_data(self):
        X_all = []
        y_all = []

        for i in range(len(self.years) - 1):
            ndvi_now = self.ndvi_maps[i].flatten()
            ndbi_now = self.ndbi_maps[i].flatten()
            year_diff = self.years[i + 1] - self.years[i]

            X = np.column_stack([ndvi_now, ndbi_now,
                                 np.full_like(ndvi_now, year_diff)])

            y = (self.ndbi_maps[i + 1] - self.ndbi_maps[i]).flatten()

            X_all.append(X)
            y_all.append(y)

        X = np.vstack(X_all)
        y = np.concatenate(y_all)

        mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        return X[mask], y[mask]

    def train_model(self):
        X, y = self.prepare_training_data()

        if X.shape[0] == 0:
            print("no data to train model")
            return None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print("model trained")
        print("mse:", mse)
        print("r2:", r2)

        return y_test, y_pred

    def predict_future(self, future_year):
        last_ndvi = self.ndvi_maps[-1].flatten()
        last_ndbi = self.ndbi_maps[-1].flatten()
        year_diff = future_year - self.years[-1]

        X_future = np.column_stack([
            last_ndvi,
            last_ndbi,
            np.full_like(last_ndvi, year_diff)
        ])

        mask = ~np.isnan(X_future).any(axis=1)
        preds = self.model.predict(X_future[mask])

        growth = np.full_like(last_ndbi, np.nan)
        growth[mask] = preds

        self.predictions = growth.reshape(self.ndbi_maps[-1].shape)
        return self.predictions


def main():

    path = "/Users/huriatahiry/PycharmProjects/ResearchGIS/LE07_L2SP_119062_20240119_20240215_02_T2"

    processor = LandsatProcessor([path], [2024])
    ndvi_maps, ndbi_maps = processor.process_all_images()

    if len(ndvi_maps) == 0:
        print("no images loaded")
        return

    years = [2020, 2022, 2024]
    ndvi_maps = [
        ndvi_maps[0] + np.random.normal(0, 0.05, ndvi_maps[0].shape),
        ndvi_maps[0] + np.random.normal(0, 0.02, ndvi_maps[0].shape),
        ndvi_maps[0]
    ]

    ndbi_maps = [
        ndbi_maps[0] - 0.08,
        ndbi_maps[0] - 0.04,
        ndbi_maps[0]
    ]

    predictor = UrbanSprawlPredictor(ndvi_maps, ndbi_maps, years)
    y_test, y_pred = predictor.train_model()

    future = predictor.predict_future(2027)
    print("future prediction done")


if __name__ == "__main__":
    main()
