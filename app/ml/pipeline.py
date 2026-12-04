from datetime import datetime
import json
import math
import os
from typing import Dict, List, Optional
import joblib
import numpy as np
import tensorflow as tf
from app.ml.custom_layers import GCNLayer

ALL_STATIONS: List[str] = [
    "AGU", "ATM", "CEN", "COU", "LDO", "MIR",
    "OBL", "TLA", "VAL", "PIN", "SFE", "SAN", "SMT",
]


class AirQualityCorrectionPipeline:
    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts_dir = artifacts_dir

        # 1. Cargar artefactos GCN
        gcn_path = os.path.join(artifacts_dir, "gcn_PM10.keras")
        weather_scaler_path = os.path.join(artifacts_dir, "weather_scaler.pkl")
        adj_path = os.path.join(artifacts_dir, "weather_A_norm.npy")

        self.gcn_model = tf.keras.models.load_model(
            gcn_path, custom_objects={"GCNLayer": GCNLayer}
        )
        self.gcn_scaler = joblib.load(weather_scaler_path)
        self.a_norm = np.load(adj_path).astype(np.float32)

        # 2. Cargar artefactos Autoencoder
        ae_path = os.path.join(artifacts_dir, "ae_PM10.keras")
        ae_scaler_path = os.path.join(artifacts_dir, "ae_scaler.pkl")
        ae_stations_path = os.path.join(artifacts_dir, "ae_stations.json")
        ae_thresholds_path = os.path.join(artifacts_dir, "ae_thresholds.json")

        self.ae_model = tf.keras.models.load_model(ae_path)
        self.ae_scaler = joblib.load(ae_scaler_path)

        with open(ae_stations_path, "r", encoding="utf-8") as f:
            self.ae_stations: List[str] = json.load(f)

        with open(ae_thresholds_path, "r", encoding="utf-8") as f:
            self.ae_thresholds: Dict[str, float] = json.load(f)

    @staticmethod
    def _is_invalid_reading(val: Optional[float]) -> bool:
        if val is None:
            return True
        if math.isnan(val) or math.isinf(val):
            return True
        if val < 0.0 or val > 1000.0:
            return True
        return False

    def _dict_to_vector(
        self, readings: Dict[str, Optional[float]], station_order: List[str], fill_value: float = 0.0
    ) -> np.ndarray:
        vec = np.zeros((1, len(station_order)), dtype=np.float32)
        for i, st in enumerate(station_order):
            val = readings.get(st)
            if self._is_invalid_reading(val):
                vec[0, i] = fill_value
            else:
                vec[0, i] = float(val)
        return vec

    def detect_anomalies(
        self, current_readings: Dict[str, Optional[float]]
    ) -> Dict[str, dict]:
        """
        Evalúa cada estación:
        - Si falta o está fuera de rango físico (<0 o >1000), marca anomalía directa.
        - Para las estaciones activas en el Autoencoder, evalúa el error de reconstrucción MAE.
        """
        report: Dict[str, dict] = {}
        invalid_stations = set()

        for st in ALL_STATIONS:
            val = current_readings.get(st)
            if self._is_invalid_reading(val):
                invalid_stations.add(st)
                report[st] = {
                    "is_anomalous": True,
                    "reason": "missing_or_out_of_range",
                    "reconstruction_error": None,
                    "threshold": self.ae_thresholds.get(st),
                }

        # Preparar vector para el Autoencoder usando medianas del scaler si alguna lectura falta
        ae_raw = np.zeros((1, len(self.ae_stations)), dtype=np.float32)
        for i, st in enumerate(self.ae_stations):
            val = current_readings.get(st)
            if self._is_invalid_reading(val):
                ae_raw[0, i] = float(self.ae_scaler.center_[i])
            else:
                ae_raw[0, i] = float(val)

        ae_scaled = self.ae_scaler.transform(ae_raw)
        ae_recon = self.ae_model.predict(ae_scaled, verbose=0)
        mae_per_station = np.abs(ae_scaled - ae_recon)[0]

        for i, st in enumerate(self.ae_stations):
            if st in invalid_stations:
                continue
            err = float(mae_per_station[i])
            thresh = float(self.ae_thresholds.get(st, 1.5))
            is_anom = err > thresh
            report[st] = {
                "is_anomalous": is_anom,
                "reason": "autoencoder_reconstruction_error" if is_anom else "normal",
                "reconstruction_error": round(err, 4),
                "threshold": round(thresh, 4),
            }

        # Estaciones inactivas en el Autoencoder pero válidas en lectura
        for st in ALL_STATIONS:
            if st not in report:
                report[st] = {
                    "is_anomalous": False,
                    "reason": "normal",
                    "reconstruction_error": None,
                    "threshold": None,
                }

        return report

    def run_unified_pipeline(
        self,
        timestamp: datetime,
        current_readings: Dict[str, Optional[float]],
        lag_1h: Optional[Dict[str, Optional[float]]] = None,
        lag_2h: Optional[Dict[str, Optional[float]]] = None,
        lag_3h: Optional[Dict[str, Optional[float]]] = None,
        lag_24h: Optional[Dict[str, Optional[float]]] = None,
    ) -> dict:
        # Paso 1: Detección con Autoencoder
        anomaly_report = self.detect_anomalies(current_readings)
        anomalous_stations = [
            st for st, info in anomaly_report.items() if info["is_anomalous"]
        ]

        # Si no hay ninguna anomalía, devolvemos las lecturas originales intactas
        if not anomalous_stations:
            clean_readings = {
                st: round(float(current_readings[st]), 2) for st in ALL_STATIONS
            }
            return {
                "timestamp": timestamp.isoformat(),
                "anomalies_detected": False,
                "anomalous_stations": [],
                "station_diagnostics": anomaly_report,
                "raw_readings": current_readings,
                "corrected_readings": clean_readings,
                "gcn_full_prediction": clean_readings,
            }

        # Paso 2: Preparar tensor (1, 13, 8) para la GCN
        num_nodes = len(ALL_STATIONS)
        X_graph = np.zeros((1, num_nodes, 8), dtype=np.float32)

        # Escalar lectura actual (las estaciones anómalas se enmascaran a 0.0 tras escalar)
        curr_vec = self._dict_to_vector(current_readings, ALL_STATIONS, fill_value=0.0)
        curr_scaled = self.gcn_scaler.transform(curr_vec)[0]
        for i, st in enumerate(ALL_STATIONS):
            if anomaly_report[st]["is_anomalous"]:
                curr_scaled[i] = 0.0  # Enmascaramiento idéntico a train.py

        def scale_lag(lag_dict: Optional[Dict[str, Optional[float]]]) -> np.ndarray:
            if not lag_dict:
                return np.zeros((num_nodes,), dtype=np.float32)
            raw_v = self._dict_to_vector(lag_dict, ALL_STATIONS, fill_value=np.nan)
            # Reemplazar NaN por mediana del scaler antes de transformar para evitar NaNs
            for idx in range(num_nodes):
                if np.isnan(raw_v[0, idx]):
                    raw_v[0, idx] = float(self.gcn_scaler.center_[idx])
            return self.gcn_scaler.transform(raw_v)[0]

        s_lag1 = scale_lag(lag_1h)
        s_lag2 = scale_lag(lag_2h)
        s_lag3 = scale_lag(lag_3h)
        s_lag24 = scale_lag(lag_24h)

        hour = timestamp.hour
        dow = timestamp.weekday()
        hour_sin = math.sin(2.0 * math.pi * hour / 24.0)
        hour_cos = math.cos(2.0 * math.pi * hour / 24.0)
        dow_sin = math.sin(2.0 * math.pi * dow / 7.0)

        for i in range(num_nodes):
            X_graph[0, i, 0] = curr_scaled[i]
            X_graph[0, i, 1] = s_lag1[i]
            X_graph[0, i, 2] = s_lag2[i]
            X_graph[0, i, 3] = s_lag3[i]
            X_graph[0, i, 4] = s_lag24[i]
            X_graph[0, i, 5] = hour_sin
            X_graph[0, i, 6] = hour_cos
            X_graph[0, i, 7] = dow_sin

        A_batch = np.expand_dims(self.a_norm, axis=0)
        pred_scaled = self.gcn_model.predict(
            {"node_features": X_graph, "adjacency_matrix": A_batch}, verbose=0
        )
        pred_scaled_2d = pred_scaled[:, :, 0]  # (1, 13)
        pred_unscaled = self.gcn_scaler.inverse_transform(pred_scaled_2d)[0]
        pred_unscaled = np.clip(pred_unscaled, 0.0, None)

        gcn_full_prediction = {
            st: round(float(pred_unscaled[i]), 2)
            for i, st in enumerate(ALL_STATIONS)
        }

        corrected_readings = {}
        for i, st in enumerate(ALL_STATIONS):
            if anomaly_report[st]["is_anomalous"]:
                corrected_readings[st] = gcn_full_prediction[st]
            else:
                corrected_readings[st] = round(float(current_readings[st]), 2)

        return {
            "timestamp": timestamp.isoformat(),
            "anomalies_detected": True,
            "anomalous_stations": anomalous_stations,
            "station_diagnostics": anomaly_report,
            "raw_readings": current_readings,
            "corrected_readings": corrected_readings,
            "gcn_full_prediction": gcn_full_prediction,
        }