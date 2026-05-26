import cv2
import time
import numpy as np
import threading
import torch
from fastapi import FastAPI, Depends, HTTPException, Body, Form, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from sqlalchemy.orm import Session
from ultralytics import YOLO
from shapely.geometry import Polygon
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import socket
import struct
import models, schemas
from database import engine, get_db, SessionLocal
#print(torch.__version__)

models.Base.metadata.create_all(bind=engine)
slot_counters = {} 
CONFIRM_THRESHOLD = 10 
tablo_executor = ThreadPoolExecutor(max_workers=4)
clahe_processor = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

def preprocess_frame(frame): 
    if frame is None:
        return None
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB) 
    l, a, b = cv2.split(lab) 
    cl = clahe_processor.apply(l) 
    limg = cv2.merge((cl, a, b)) 
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR) 
    
class CameraStream:
    def __init__(self, url):
        self.url = 0 if url == "0" else url
        self.cap = cv2.VideoCapture(self.url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.proccesed_frame = None
        self.success = False
        self.lock = threading.Lock()
        self.stop = False
        threading.Thread(target=self._update, daemon=True).start()

    def _update(self): 
        while not self.stop: 
            if self.cap is None or not self.cap.isOpened(): 
               # print(f"[RECONNECT] Попытка переподключения к {self.url}...") 
                if self.cap: 
                    self.cap.release() 
                self.cap = cv2.VideoCapture(self.url) 
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
                
                if not self.cap.isOpened():
                    with self.lock:
                        self.success = False
                    time.sleep(5)
                    continue
            ok, frame = self.cap.read() 
            
            if ok and frame is not None: 
                processed = preprocess_frame(frame)             
                with self.lock: 
                    self.frame = frame.copy() 
                    self.proccesed_frame = processed  
                    self.success = True 
            else: 
                with self.lock:
                    self.success = False
               # print(f"[ERROR] Потерян поток кадров: {self.url}.")
                if self.cap:
                    self.cap.release()
                self.cap = None
                time.sleep(2) 

class StreamManager:
    def __init__(self):
        self.streams = {}

    def update_streams(self, cameras):
        active_ids = {cam.id for cam in cameras}
        # Удаляем старые
        for cid in list(self.streams.keys()):
            if cid not in active_ids:
                print(f"[SYSTEM] Остановка потока ID: {cid}")
                self.streams[cid].stop = True 
                del self.streams[cid]
        for cam in cameras:
            if cam.id not in self.streams:
                self.streams[cam.id] = CameraStream(cam.rtsp_url)

    def get_frame(self, camera_id, url=None):
        if camera_id not in self.streams and url:
            self.streams[camera_id] = CameraStream(url)
        
        stream = self.streams.get(camera_id)
        if stream:
            with stream.lock:
                if stream.success and stream.frame is not None:
                    return stream.frame.copy()
        return None

stream_manager = StreamManager()

# Загрузка модели на GPU 
try: 
    model = YOLO('yolov8n.pt') 
    print(f"--- [OK] Модель YOLOv8 успешно загружена ---") 
except Exception as e: 
    print(f"--- [!] Ошибка инициализации YOLO: {e} ---") 

# if torch.cuda.is_available():
#     print(f"PyTorch видит видеокарту: {torch.cuda.get_device_name(0)}")
# else:
#     print("ВНИМАНИЕ: CUDA недоступна в PyTorch, вычисления пойдут на CPU!")

CRC_TABLE = [0, 94, 188, 226, 97, 63, 221, 131, 194, 156, 126, 32, 163, 253, 31, 65, 157, 195, 33, 127, 252, 162, 64, 30, 95, 1, 227, 189, 62, 96, 130, 220, 35, 125, 159, 193, 66, 28, 254, 160, 225, 191, 93, 3, 128, 222, 60, 98, 190, 224, 2, 92, 223, 129, 99, 61, 124, 34, 192, 158, 29, 67, 161, 255, 70, 24, 250, 164, 39, 121, 155, 197, 132, 218, 56, 102, 229, 187, 89, 7, 219, 133, 103, 57, 186, 228, 6, 88, 25, 71, 165, 251, 120, 38, 196, 154, 101, 59, 217, 135, 4, 90, 184, 230, 167, 249, 27, 69, 198, 152, 122, 36, 248, 166, 68, 26, 153, 199, 37, 123, 58, 100, 134, 216, 91, 5, 231, 185, 140, 210, 48, 110, 237, 179, 81, 15, 78, 16, 242, 172, 47, 113, 147, 205, 17, 79, 173, 243, 112, 46, 204, 146, 211, 141, 111, 49, 178, 236, 14, 80, 175, 241, 19, 77, 206, 144, 114, 44, 109, 51, 209, 143, 12, 82, 176, 238, 50, 108, 142, 208, 83, 13, 239, 177, 240, 174, 76, 18, 145, 207, 45, 115, 202, 148, 118, 40, 171, 245, 23, 73, 8, 86, 180, 234, 105, 55, 213, 139, 87, 9, 235, 181, 54, 104, 138, 212, 149, 203, 41, 119, 244, 170, 72, 22, 233, 183, 85, 11, 136, 214, 52, 106, 43, 117, 151, 201, 74, 20, 246, 168, 116, 42, 200, 150, 21, 75, 169, 247, 182, 232, 10, 84, 215, 137, 107, 53]

def calculate_cs(data): 
    cslo = 0 
    cshi_sum = 0 
    for b in data: 
        cslo = CRC_TABLE[cslo ^ b] 
        cshi_sum += (b ^ 0xFF) & 0xFF     
    return cslo, cshi_sum & 0x3F

def cs2word_v2(cslo, cshi):
    b1 = (cslo & 0x7F) | 0x80
    cslo_bit8 = (cslo >> 7) & 0x01
    b2 = (((cshi & 0x3F) << 1) | cslo_bit8) | 0x80
    return struct.pack('<BB', b1, b2)

def encode_payload(data):
    res = bytearray()
    for b in data:
        b_prime = b ^ 0x80
        if b_prime < 0x20 or b_prime == 0x7F:
            res.extend([0x7F, b_prime | 0x80])
        else:
            res.append(b_prime)
    return res
def decode_payload(encoded_data):
    res = bytearray()
    i = 0
    while i < len(encoded_data):
        b = encoded_data[i]
        if b == 0x7F:
            i += 1
            if i < len(encoded_data):
                b_orig = (encoded_data[i] & 0x7F) ^ 0x80
                res.append(b_orig)
        else:
            res.append(b ^ 0x80)
        i += 1
    return res

def parse_v2_packet(packet_bytes):
    try:
        if len(packet_bytes) < 8 or packet_bytes[0] != 0x02 or packet_bytes[-1] != 0x03:
            return None
        encoded_body = packet_bytes[3:-3]
        v2_packet = decode_payload(encoded_body)
        header = struct.unpack('<HHBBBBH', v2_packet[:10])
        return {"src_addr": header[0], "status": header[5]}
    except:
        return None

def check_tablo_online(host, port, slave_id):
    try:
        v2_packet = struct.pack('<HHBBBBH', 0x0000, slave_id, 0xA1, 0x01, 0x00, 0x80, 0)
        cslo, cshi = calculate_cs(v2_packet)
        v2_len = len(v2_packet)
        final_pkt = bytearray([0x02])
        final_pkt.extend(cs2word_v2(v2_len & 0xFF, (v2_len >> 8) & 0xFF))
        final_pkt.extend(encode_payload(v2_packet))
        final_pkt.extend(cs2word_v2(cslo, cshi))
        final_pkt.append(0x03)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            s.connect((host, port))
            s.sendall(final_pkt)
            response = s.recv(1024)
            data = parse_v2_packet(response)
            return data is not None and data['status'] == 0x00
    except Exception as e:
        print(f"[ping error ]: {e}")
        return False
    
def background_update_tablo(zone_id):
    db = SessionLocal()
    try:
        update_rs485_display(db, zone_id)
    except Exception as e:
        print(f"[ASYNC TABLO ERROR] {e}")
    finally:
        db.close()

tablo_locks = {}
locks_lock = threading.Lock()

def update_rs485_display(db, zone_id):
    config = db.query(models.RS485Setting).filter(models.RS485Setting.zone_id == zone_id).first()
    if not config or not config.host: 
        return
    with locks_lock:
        if config.host not in tablo_locks:
            tablo_locks[config.host] = threading.Lock()
    
    with tablo_locks[config.host]:
        free_count = db.query(models.ParkingSlot).filter(
            models.ParkingSlot.zone_id == zone_id,
            models.ParkingSlot.is_occupied == False,
            models.ParkingSlot.coordinates != None
        ).count()

        try:
            text_bytes = str(free_count).encode('cp1251')
           # data_len = len(text_bytes)
            params_len = 9
            data_len = params_len + len(text_bytes)  
            v2_header = struct.pack('<HHBBBBH', 0x0000, config.slave_id, 0xA1, 0x0F, 0x00, 0x80, data_len)
            v2_params = struct.pack('BBBBBBBBB',
                0, 0, 1, 0x80, 0, 0, 0, 0, 0
            )
            v2_packet = v2_header + v2_params + text_bytes
            cslo, cshi = calculate_cs(v2_packet)
            v2_len = len(v2_packet)
            final_pkt = bytearray([0x02])
            final_pkt.extend(cs2word_v2(v2_len & 0xFF, (v2_len >> 8) & 0xFF))
            final_pkt.extend(encode_payload(v2_packet))
            final_pkt.extend(cs2word_v2(cslo, cshi))
            final_pkt.append(0x03)

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(3.0)
                s.connect((config.host, config.port))
                s.sendall(final_pkt)
                if not config.is_online: 
                    config.is_online = True
                    db.add(config)
                    db.commit()
            
            print(f"[TABLO] Зона {zone_id} ({config.host}): {free_count} мест")

        except Exception as e:
            print(f"[TABLO ERROR] {config.host}: {e}")
            if config.is_online:
                config.is_online = False
                db.add(config)
                db.commit()            

# def cs2word_v2(cslo, cshi):
#     res = (0x8080 | cslo | ((cslo << 1) & 0x100) | (cshi << 9))
#     return struct.pack('<H', res)

def calculate_batch_overlaps(detected_cars, slot_coordinates, w, h):
    if not detected_cars or not slot_coordinates:
        return [0.0] * len(slot_coordinates)

    car_polygons = []
    for car in detected_cars:
        try:
            x1, y1, x2, y2 = car
            norm_x1 = x1 / w
            norm_y1 = y1 / h
            norm_x2 = x2 / w
            norm_y2 = y2 / h
            car_poly = Polygon([
                (norm_x1, norm_y1), 
                (norm_x2, norm_y1), 
                (norm_x2, norm_y2), 
                (norm_x1, norm_y2)
            ])
            
            if car_poly.is_valid:
                car_polygons.append(car_poly)
        except Exception:
            continue

    max_overlaps_per_slot = []
    
    for slot in slot_coordinates:
        try:
            slot_poly = Polygon([(p[0], p[1]) for p in slot])      
            if not slot_poly.is_valid or slot_poly.area == 0:
                max_overlaps_per_slot.append(0.0)
                continue
                
            max_overlap = 0.0
            for car_poly in car_polygons:
                if slot_poly.intersects(car_poly):
                    intersection_area = slot_poly.intersection(car_poly).area
                    overlap_percent = (intersection_area / slot_poly.area) * 100.0
                    if overlap_percent > max_overlap:
                        max_overlap = overlap_percent
                        
            max_overlaps_per_slot.append(max_overlap)
            
        except Exception:
            max_overlaps_per_slot.append(0.0)

    return max_overlaps_per_slot
    
def preprocсes_frame(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Применяем адаптивное выравнивание контраста
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    cl = clahe.apply(l)
    
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


def run_detector():
    db = SessionLocal()
    try:
        cameras = db.query(models.Camera).all()
        slots_by_cam = {cam.id: db.query(models.ParkingSlot).filter(models.ParkingSlot.camera_id == cam.id).all() for cam in cameras}
    except Exception as e:
        print(f"[DB READ ERROR] Не удалось загрузить конфигурацию парковки: {e}")
        return
    finally:
        db.close()

    processed_frames = []
    active_cameras = []

    for cam in cameras:
        stream = stream_manager.streams.get(cam.id)
        if stream and stream.frame is not None:
            processed_frames.append(stream.proccesed_frame.copy())
            active_cameras.append(cam)
    if not processed_frames: return
    results = model(processed_frames, conf=0.25, imgsz=640, verbose=False)
    updated_zones = set()
    slots_to_update = []    
    for i, res in enumerate(results): 
        camera = active_cameras[i]
        h, w = processed_frames[i].shape[:2] 
        detected_cars = []  
        if res.boxes is not None:
            for box in res.boxes: 
                class_id = int(box.cls.item()) if hasattr(box.cls, "item") else int(box.cls)
                conf = float(box.conf.item()) if hasattr(box.conf, "item") else float(box.conf)
                # print(f" -> YOLOНайден объект класса {class_id} с уверенностью {conf:.2f}")
                
                if class_id in (2, 3, 5, 7): # car, motorcycle, bus, truck 
                    coords = box.xyxy[0].cpu().numpy().tolist() if len(box.xyxy.shape) > 1 else box.xyxy.cpu().numpy().tolist()
                    detected_cars.append(coords) 
 
        slots = slots_by_cam.get(camera.id, []) 
        valid_slots = [s for s in slots if s.coordinates] 
        max_overlaps = [0.0] * len(valid_slots)
        
        if valid_slots and detected_cars: 
            slot_coords = [s.coordinates for s in valid_slots] 
            max_overlaps = calculate_batch_overlaps(detected_cars, slot_coords, w, h) 
        for idx, slot in enumerate(valid_slots): 
            max_overlap = max_overlaps[idx] 
            slot_id = slot.id 
 
            if slot_id not in slot_counters: 
                slot_counters[slot_id] = 0 
            if max_overlap > 25: 
                slot_counters[slot_id] = min(slot_counters[slot_id] + 2, CONFIRM_THRESHOLD) 
            else: 
                slot_counters[slot_id] = max(slot_counters[slot_id] - 2, 0) 
            new_status = True if slot_counters[slot_id] > 0 else False          
            if slot.is_occupied != new_status: 
                slots_to_update.append({
                    "id": slot.id,
                    "is_occupied": new_status,
                    "zone_id": slot.zone_id
                })
                updated_zones.add(slot.zone_id) 

        if slots_to_update: 
            db = SessionLocal() 
            try: 
                for update_data in slots_to_update:

                    db.query(models.ParkingSlot).\
                        filter(models.ParkingSlot.id == update_data["id"]).\
                        update({"is_occupied": update_data["is_occupied"]})
                
                db.commit()
                # print(f"[DB SUCCESS] Статусы успешно зафиксированы в БД.")

                if updated_zones: 
                    for zone_id in updated_zones: 
                        # print(f"[TABLO] Отправка команды обновления для зоны ID: {zone_id}")
                        tablo_executor.submit(background_update_tablo, zone_id) 
                        
            except Exception as e:
                db.rollback() 
                # print(f"[CRITICAL DB ERROR] Не удалось сохранить изменения: {e}") 
            finally: 
                db.close()   

def detector_worker():

    while True:
        try:
            run_detector()
        except Exception as e:
            time.sleep(10)
        time.sleep(3) 

def health_check_worker():

    while True:
        db = SessionLocal()
        try:
            configs = db.query(models.RS485Setting).all()
            for cfg in configs:
                is_online = check_tablo_online(cfg.host, cfg.port, cfg.slave_id)
                cfg.is_online = is_online 
                db.add(cfg)
                status = "OK" if is_online else "OFFLINE"
            db.commit()
        except Exception as e:
            print(f"[HEALTH ERROR] {e}")
        finally:
            db.close()
        time.sleep(10)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[SYSTEM] Запуск фоновых сервисов...")
    db = SessionLocal()
    try:
        cameras = db.query(models.Camera).all()
        stream_manager.update_streams(cameras)
    finally:
        db.close()

    threading.Thread(target=detector_worker, daemon=True).start()
    threading.Thread(target=health_check_worker, daemon=True).start()
    yield
    print("[SYSTEM] Остановка фоновых сервисов...")

app = FastAPI(lifespan=lifespan)
async def gen_frames(camera_id: int):
    import asyncio
    while True:
        stream = stream_manager.streams.get(camera_id)
        if stream is None:
            await asyncio.sleep(0.5)
            continue
            
        frame = None
        with stream.lock:
            if stream.success and stream.frame is not None:
                frame = stream.frame.copy() 
                
        if frame is None:
            await asyncio.sleep(0.3)
            continue
            
        try:
            # small_frame = cv2.resize(frame, (960, 540)) 
            small_frame = cv2.resize(frame, (1280, 720)) 
            ret, buffer = cv2.imencode('.jpg', small_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            
            if not ret:
                await asyncio.sleep(0.03)
                continue
                
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

            await asyncio.sleep(0.04)
            
        except Exception as e:
            # print(f"[STREAM ERROR] Сбой камеры {camera_id}: {e}")
            await asyncio.sleep(0.5)


# --- ЭНДПОИНТЫ ---
@app.get("/", response_class=HTMLResponse)
def read_root():
    with open("index.html", "r", encoding="utf-8") as f: return f.read()

@app.get("/stats/")
def get_stats(db: Session = Depends(get_db)):
    zones = db.query(models.Zone).all()
    res = []
    total_all = 0
    for z in zones:
        free = db.query(models.ParkingSlot).filter(
            models.ParkingSlot.zone_id == z.id, 
            models.ParkingSlot.is_occupied == False,
            models.ParkingSlot.coordinates != None
        ).count()
        total_all += free
        tablo_status = False
        if z.rs485_config:
            tablo_status = z.rs485_config.is_online
        res.append({
            "zone": z.name, 
            "free": free,
            "tablo_online": tablo_status})
    return {"zones": res, "total_all": total_all}

@app.get("/cameras/{camera_id}/slots")
def get_slots(camera_id: int, db: Session = Depends(get_db)):
    db.expire_all()
    cam = db.query(models.Camera).filter(models.Camera.id == camera_id).first()
    return db.query(models.ParkingSlot).filter(models.ParkingSlot.camera_id == camera_id).all() if cam else []

@app.get("/cameras/{camera_id}")
def get_camera(camera_id: int, db: Session = Depends(get_db)):
    cam = db.query(models.Camera).filter(models.Camera.id == camera_id).first()
    if not cam: 
        raise HTTPException(status_code=404, detail="Камера не найдена")
    return {
        "id": cam.id,
        "name": cam.name,
        "rtsp_url": cam.rtsp_url,
        "zone_id": cam.zone_id
    }

@app.put("/zones/{zone_id}")
def update_zone(zone_id: int, name: str, db: Session = Depends(get_db)):
    db_zone = db.query(models.Zone).filter(models.Zone.id == zone_id).first()
    if not db_zone:
        raise HTTPException(status_code=404, detail="Зона не найдена")
    
    db_zone.name = name
    db.commit()
    return {"status": "success", "new_name": name}

@app.put("/cameras/{camera_id}")
def update_camera(camera_id: int, name: str, rtsp_url: str, db: Session = Depends(get_db)):
    
    db_cam = db.query(models.Camera).filter(models.Camera.id == camera_id).first()
    if not db_cam:
        raise HTTPException(status_code=404, detail="Камера не найдена")
    url_changed = db_cam.rtsp_url != rtsp_url
    db_cam.name = name
    db_cam.rtsp_url = rtsp_url
    db.commit()
    
    if url_changed and camera_id in stream_manager.streams:
        # print(f"[SYSTEM] Перезапуск потока из-за смены URL: {name}")
        stream_manager.streams[camera_id].stop = True
        del stream_manager.streams[camera_id]
        
    return {"status": "updated"}

@app.get("/zones-with-cameras/", response_model=list[schemas.ZoneResponse])
def get_zones_content(db: Session = Depends(get_db)): return db.query(models.Zone).all()

@app.post("/zones/")
def create_zone(name: str, db: Session = Depends(get_db)):
    nz = models.Zone(name=name); db.add(nz); db.commit(); db.refresh(nz); return nz

@app.post("/zones/{zone_id}/cameras")
def create_camera(zone_id: int, name: str, rtsp_url: str, db: Session = Depends(get_db)):
    nc = models.Camera(name=name, rtsp_url=rtsp_url, zone_id=zone_id); db.add(nc); db.commit(); db.refresh(nc); return nc

@app.post("/cameras/{camera_id}/create-slot")
def create_slot(camera_id: int, slot_number: str, db: Session = Depends(get_db)):
    cam = db.query(models.Camera).filter(models.Camera.id==camera_id).first()
    ns = models.ParkingSlot(zone_id=cam.zone_id, camera_id=cam.id, slot_number=slot_number)
    db.add(ns); db.commit(); db.refresh(ns); 
    update_rs485_display(db, cam.zone_id) 
    return ns

@app.post("/slots/{slot_id}/set-coordinates")
def set_coords(slot_id: int, coords: list = Body(...), db: Session = Depends(get_db)):
    slot = db.query(models.ParkingSlot).filter(models.ParkingSlot.id==slot_id).first()
    if slot:
        slot.coordinates = coords
        db.commit()
        update_rs485_display(db, slot.zone_id)
    return {"ok": True}

@app.get("/cameras/{camera_id}/video")
async def video_feed(camera_id: int):
    if camera_id not in stream_manager.streams:
        db = SessionLocal()
        try:
            cameras = db.query(models.Camera).all()
            stream_manager.update_streams(cameras)
        finally:
            db.close()
            
    if camera_id not in stream_manager.streams:
        raise HTTPException(status_code=404, detail="Камера не найдена или не запущена")
        
    return StreamingResponse(
        gen_frames(camera_id), 
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.delete("/slots/{slot_id}")
def del_slot(slot_id: int, db: Session = Depends(get_db)):
    slot = db.query(models.ParkingSlot).filter(models.ParkingSlot.id==slot_id).first()
    if slot:
        z_id = slot.zone_id
        db.delete(slot)
        db.commit()
        update_rs485_display(db, z_id)
    return {"ok": True}

@app.delete("/cameras/{camera_id}")
def del_cam(camera_id: int, db: Session = Depends(get_db)):
    db.query(models.Camera).filter(models.Camera.id==camera_id).delete()
    db.commit()
    if camera_id in stream_manager.streams:
        stream_manager.streams[camera_id].stop = True
        del stream_manager.streams[camera_id]
    return {"ok": True}

@app.delete("/zones/{zone_id}")
def del_zone(zone_id: int, db: Session = Depends(get_db)):
    db.query(models.Zone).filter(models.Zone.id==zone_id).delete(); db.commit(); return {"ok": True}

@app.post("/zones/{zone_id}/rs485-settings")
def save_rs485_settings(
    zone_id: int, 
    host: str = Form(...), 
    port: int = Form(5000), 
    slave_id: int = Form(1), 
    db: Session = Depends(get_db)
    ):
    db_setting = db.query(models.RS485Setting).filter(models.RS485Setting.zone_id == zone_id).first()
    if db_setting:
        db_setting.host = host
        db_setting.port = port
        db_setting.slave_id = slave_id
    else:
        db_setting = models.RS485Setting(
            zone_id=zone_id, 
            host=host, 
            port=port, 
            slave_id=slave_id
        )
        db.add(db_setting)
    
    db.commit()
    return {"status": "success", "message": f"Настройки табло для зоны {zone_id} сохранены"}

@app.delete("/zones/{zone_id}/rs485-settings")
def delete_rs485_settings(zone_id: int, db: Session = Depends(get_db)):
    db.query(models.RS485Setting).filter(models.RS485Setting.zone_id == zone_id).delete()
    db.commit()
    return {"status": "success", "message": "Настройки табло удалены"}

@app.get("/zones/{zone_id}/rs485-settings")
def get_rs485_settings(zone_id: int, db: Session = Depends(get_db)):
    setting = db.query(models.RS485Setting).filter(models.RS485Setting.zone_id == zone_id).first()
    if not setting:
        return {"host": "", "port": 5000, "slave_id": 1}
    return setting

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=9999, reload=True)