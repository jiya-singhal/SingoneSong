# have used simple SQLite via SQLAlchemy
from sqlalchemy import create_engine, Column, Integer, String, Float, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import os

DB_URL = os.getenv("DATABASE_URL", "sqlite:///./audio_metadata.db")
engine = create_engine(DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Audio(Base):
    __tablename__ = "audios"
    id = Column(Integer, primary_key=True, index=True)
    file_path = Column(String, unique=True, nullable=False)
    title = Column(String, default="")
    tags = Column(String, default="")    # comma-separated
    # features stored as floats
    tempo = Column(Float)
    spectral_centroid = Column(Float)
    rms = Column(Float)
    duration = Column(Float)
    zcr = Column(Float)
    rolloff = Column(Float)
    meta = Column(Text, default="")

def init_db():
    Base.metadata.create_all(bind=engine)
