from datetime import datetime
from sqlalchemy import Boolean, Column, DateTime, Integer, JSON, String
from app.db.database import Base


class Station(Base):
    __tablename__ = "stations"

    code = Column(String(10), primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    municipality = Column(String(100), nullable=False)


class AirQualityReading(Base):
    __tablename__ = "air_quality_readings"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    reading_timestamp = Column(DateTime, nullable=False, index=True)
    pollutant = Column(String(16), default="PM10", nullable=False)
    anomalies_detected = Column(Boolean, default=False, nullable=False)
    anomalous_stations = Column(JSON, nullable=False)
    raw_readings = Column(JSON, nullable=False)
    corrected_readings = Column(JSON, nullable=False)
    diagnostics = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)