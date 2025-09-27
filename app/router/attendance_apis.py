from fastapi import FastAPI, UploadFile, File, Form, HTTPException, APIRouter
from typing import List
from utils.face_utils4 import register_faces, mark_attendance
from starlette.responses import JSONResponse
from db import mongodb_connection

db = mongodb_connection()

router = APIRouter(
    prefix="/attendance",
    tags=["attendance"]
)

@router.post("/register-face")
async def register_face(
    name: str = Form(...),
    images: List[UploadFile] = File(...),
    enrollment: str = Form(...)
):
    if len(images) != 5:
        raise HTTPException(status_code=400, detail="Exactly 5 images are required.")
    try:
        result = await register_faces(enrollment, name, images)
        return JSONResponse(content=result, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/mark-attendance")
async def mark_attendance_api(
    name: str = Form(...),
    image: UploadFile = File(...),
    enrollment: str = Form(...),
    lat: float = Form(...),
    lng: float = Form(...),
    address: str = Form(...)
):
    try:
        result = await mark_attendance(enrollment, name, image, lat, lng, address)
        return JSONResponse(content=result, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))