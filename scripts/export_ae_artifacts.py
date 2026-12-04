import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import RobustScaler


def main():
    parser = argparse.ArgumentParser(
        description="Exporta scaler, columnas activas y umbrales del Autoencoder (PM10)."
    )
    parser.add_argument(
        "--excel",
        default="PM10 horarias 1993-2024.xlsx",
        help="Ruta al archivo Excel de PM10 horarias.",
    )
    parser.add_argument(
        "--ae-model",
        default="artifacts/ae_PM10.keras",
        help="Ruta al modelo Autoencoder guardado (.keras).",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts",
        help="Directorio de salida para los artefactos.",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=95.0,
        help="Percentil de error MAE para definir el umbral de anomalía (default: 95).",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_excel(args.excel)
    df["FECHA"] = pd.to_datetime(df["FECHA"], errors="coerce")
    df = df[df["FECHA"] >= pd.Timestamp("2019-01-01")].reset_index(drop=True)

    df = df.dropna(axis=1, how="all")
    df = df.drop(columns=["FECHA", "HORA"])
    active_stations = df.columns.tolist()

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.interpolate(method="linear").bfill().ffill()

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(df.values)

    ae_model = tf.keras.models.load_model(args.ae_model)
    expected_dim = ae_model.input_shape[-1]
    if len(active_stations) != expected_dim:
        raise ValueError(
            f"Discrepancia de dimensiones: el modelo espera {expected_dim} estaciones, "
            f"pero el Excel filtrado tiene {len(active_stations)} ({active_stations})."
        )

    X_pred = ae_model.predict(X_scaled, batch_size=256, verbose=0)
    abs_errors = np.abs(X_scaled - X_pred)
    percentiles = np.percentile(abs_errors, args.percentile, axis=0)

    thresholds = {
        station: float(thresh) for station, thresh in zip(active_stations, percentiles)
    }

    joblib.dump(scaler, os.path.join(args.out_dir, "ae_scaler.pkl"))
    with open(os.path.join(args.out_dir, "ae_stations.json"), "w", encoding="utf-8") as f:
        json.dump(active_stations, f, indent=2)
    with open(os.path.join(args.out_dir, "ae_thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    print(f"Artefactos exportados en '{args.out_dir}/':")
    print(f" - Estaciones activas ({len(active_stations)}): {active_stations}")
    print(f" - Umbrales MAE (p{args.percentile}): {thresholds}")


if __name__ == "__main__":
    main()