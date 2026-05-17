from sqlalchemy import Column, Integer, String, Boolean, ForeignKey, JSON
from sqlalchemy.orm import relationship
from database import Base

class Zone(Base):
    __tablename__ = "zones"
    id = Column(Integer,primary_key=True, index=True)
    name = Column(String, unique=True)
    cameras = relationship("Camera", back_populates="zone", cascade="all, delete")
    slots = relationship("ParkingSlot",back_populates="zone", cascade="all,delete")
    rs485_config = relationship("RS485Setting", uselist=False, back_populates="zone", cascade="all, delete")  

class Camera(Base):
    __tablename__ = "cameras"
    id = Column(Integer,primary_key=True, index=True)
    zone_id = Column(Integer,ForeignKey("zones.id"))
    rtsp_url = Column(String)
    name = Column(String)

    zone = relationship("Zone", back_populates="cameras")
    slots = relationship("ParkingSlot", back_populates="camera", cascade="all, delete")

class ParkingSlot(Base):
    __tablename__ = "parking_slots"
    id = Column(Integer, primary_key=True, index=True)
    zone_id = Column(Integer, ForeignKey("zones.id"))
    camera_id = Column(Integer, ForeignKey("cameras.id"))
    slot_number = Column(String)
    is_occupied = Column(Boolean, default=False)
    coordinates = Column(JSON, nullable=True)
    zone = relationship("Zone", back_populates="slots")
    camera = relationship("Camera", back_populates="slots")

class RS485Setting(Base):
    __tablename__ = "rs485_settings"
    id = Column(Integer, primary_key=True, index=True)
    zone_id = Column(Integer, ForeignKey("zones.id"), unique=True)
    host = Column(String) # IP табло
    port = Column(Integer, default=5000)
    slave_id = Column(Integer, default=1)
    is_online = Column(Boolean, default=False)
    zone = relationship("Zone", back_populates="rs485_config")

