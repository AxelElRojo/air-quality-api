from contextlib import asynccontextmanager
from datetime import timedelta
import os
from typing import List, Optional
from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.orm import Session
from app.db.database import Base, SessionLocal, engine, get_db
from app.db.models import AirQualityReading, Station
from app.ml.pipeline import AirQualityCorrectionPipeline
from app.schemas.readings import CorrectionRequest, CorrectionResponse, StationOut

SIMAJ_STATIONS = [
    ("AGU", "Las Águilas", "Zapopan"),
    ("ATM", "Atemajac", "Zapopan"),
    ("CEN", "Centro", "Guadalajara"),
    ("COU", "Country", "Guadalajara"),
    ("LDO", "Loma Dorada", "Tonalá"),
    ("MIR", "Miravalle", "Guadalajara / Tlaquepaque"),
    ("OBL", "Oblatos", "Guadalajara"),
    ("TLA", "Tlaquepaque", "San Pedro Tlaquepaque"),
    ("VAL", "Vallarta", "Guadalajara"),
    ("PIN", "Las Pintas", "El Salto"),
    ("SFE", "Santa Fe", "Tlajomulco de Zúñiga"),
    ("SAN", "Santa Anita", "Tlajomulco de Zúñiga"),
    ("SMT", "San Martín", "San Pedro Tlaquepaque"),
]

pipeline: Optional[AirQualityCorrectionPipeline] = None


def seed_stations():
    db = SessionLocal()
    try:
        if db.query(Station).count() == 0:
            for code, name, muni in SIMAJ_STATIONS:
                db.add(Station(code=code, name=name, municipality=muni))
            db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    Base.metadata.create_all(bind=engine)
    seed_stations()
    artifacts_dir = os.getenv("ARTIFACTS_DIR", "artifacts")
    pipeline = AirQualityCorrectionPipeline(artifacts_dir=artifacts_dir)
    yield


app = FastAPI(
    title="SIMAJ Air Quality Anomaly Detection & Imputation API",
    description=(
        "Middleware de inferencia para detección de anomalías (Autoencoder) "
        "e imputación espacio-temporal (GCN) de lecturas horarias de PM10."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _lookup_lag_from_db(
    db: Session, target_ts, hours_back: int
) -> Optional[dict]:
    window_start = target_ts - timedelta(hours=hours_back, minutes=30)
    window_end = target_ts - timedelta(hours=hours_back) + timedelta(minutes=30)
    row = (
        db.query(AirQualityReading)
        .filter(
            AirQualityReading.reading_timestamp >= window_start,
            AirQualityReading.reading_timestamp <= window_end,
        )
        .order_by(AirQualityReading.reading_timestamp.desc())
        .first()
    )
    return row.corrected_readings if row else None


@app.get("/health", tags=["Sistema"])
def health_check():
    return {
        "status": "ok",
        "models_loaded": pipeline is not None,
        "pollutant": "PM10",
    }


@app.get("/api/v1/stations", response_model=List[StationOut], tags=["Catálogo"])
def list_stations(db: Session = Depends(get_db)):
    return db.query(Station).order_by(Station.code).all()


@app.post("/api/v1/corregir", response_model=CorrectionResponse, tags=["Inferencia"])
def detect_and_correct(payload: CorrectionRequest, db: Session = Depends(get_db)):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Modelos aún no inicializados.")

    ts = payload.timestamp.replace(tzinfo=None)

    lag_1h = payload.lag_1h or _lookup_lag_from_db(db, ts, 1)
    lag_2h = payload.lag_2h or _lookup_lag_from_db(db, ts, 2)
    lag_3h = payload.lag_3h or _lookup_lag_from_db(db, ts, 3)
    lag_24h = payload.lag_24h or _lookup_lag_from_db(db, ts, 24)

    result = pipeline.run_unified_pipeline(
        timestamp=ts,
        current_readings=payload.readings,
        lag_1h=lag_1h,
        lag_2h=lag_2h,
        lag_3h=lag_3h,
        lag_24h=lag_24h,
    )

    db_record = AirQualityReading(
        reading_timestamp=ts,
        pollutant="PM10",
        anomalies_detected=result["anomalies_detected"],
        anomalous_stations=result["anomalous_stations"],
        raw_readings=result["raw_readings"],
        corrected_readings=result["corrected_readings"],
        diagnostics=result["station_diagnostics"],
    )
    db.add(db_record)
    db.commit()
    db.refresh(db_record)

    return CorrectionResponse(record_id=db_record.id, **result)


@app.get("/api/v1/historial", tags=["Histórico"])
def get_history(limit: int = 20, db: Session = Depends(get_db)):
    rows = (
        db.query(AirQualityReading)
        .order_by(AirQualityReading.id.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": r.id,
            "timestamp": r.reading_timestamp.isoformat(),
            "pollutant": r.pollutant,
            "anomalies_detected": r.anomalies_detected,
            "anomalous_stations": r.anomalous_stations,
            "corrected_readings": r.corrected_readings,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]

@app.get("/")
async def read_index():
    return {"message": "I love Aqours!"}