from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CorrectionRequest(BaseModel):
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Marca de tiempo de la lectura horaria (ISO 8601).",
    )
    readings: Dict[str, Optional[float]] = Field(
        ...,
        description="Lecturas actuales de PM10 (ug/m3) por estación. Usa null o un valor atípico para simular falla.",
        json_schema_extra={
            "example": {
                "AGU": 42.5,
                "ATM": 58.1,
                "CEN": None,
                "COU": 39.0,
                "LDO": 51.2,
                "MIR": 295.0,
                "OBL": 47.8,
                "TLA": 63.4,
                "VAL": 38.9,
                "PIN": 71.0,
                "SFE": 55.3,
                "SAN": 44.1,
                "SMT": 49.7,
            }
        },
    )
    lag_1h: Optional[Dict[str, Optional[float]]] = Field(
        default=None,
        description="Lecturas de 1 hora atrás (opcional; si se omite, la API intenta recuperarlas de PostgreSQL).",
    )
    lag_2h: Optional[Dict[str, Optional[float]]] = Field(
        default=None,
        description="Lecturas de 2 horas atrás (opcional).",
    )
    lag_3h: Optional[Dict[str, Optional[float]]] = Field(
        default=None,
        description="Lecturas de 3 horas atrás (opcional).",
    )
    lag_24h: Optional[Dict[str, Optional[float]]] = Field(
        default=None,
        description="Lecturas de 24 horas atrás (opcional).",
    )


class CorrectionResponse(BaseModel):
    record_id: int
    timestamp: str
    pollutant: str = "PM10"
    anomalies_detected: bool
    anomalous_stations: List[str]
    station_diagnostics: Dict[str, Any]
    raw_readings: Dict[str, Optional[float]]
    corrected_readings: Dict[str, float]
    gcn_full_prediction: Dict[str, float]


class StationOut(BaseModel):
    code: str
    name: str
    municipality: str

    class Config:
        from_attributes = True