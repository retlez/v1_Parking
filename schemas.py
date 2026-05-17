from pydantic import BaseModel
from typing import List, Optional

class CameraBase(BaseModel):
    name: str
    rtsp_url: str
    zone_id: int

class CameraCreate(CameraBase):
    pass

class CameraResponse(CameraBase):
    id: int
    class Config:
        from_attributes = True

class ZoneResponse(BaseModel):
    id: int
    name: str
    cameras: List[CameraResponse] = []
    class Config:
        from_attributes = True
class RS485SettingResponse(BaseModel):
    host: str
    port: int
    slave_id: int
    class Config:
        from_attributes = True

class ZoneResponse(BaseModel):
    id: int
    name: str
    cameras: List[CameraResponse] = []
    rs485_config: Optional[RS485SettingResponse] = None 
    
    class Config:
        from_attributes = True
