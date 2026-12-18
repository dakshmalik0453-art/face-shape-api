from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import cv2
import numpy as np
import mediapipe as mp
import math
import urllib.request

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

mp_face_mesh = mp.solutions.face_mesh

# Ek baar load hoga, har request par nahi
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
)

MAX_SIDE = 1280  # bahut badi image ko chhota karte hain (speed + consistency)


class FaceAnalysisRequest(BaseModel):
    image_url: str


def to_px(lm, w, h):
    """Normalized landmark -> pixel coordinates (aspect ratio fix)."""
    return np.array([lm.x * w, lm.y * h], dtype=np.float64)


def dist(a, b):
    return float(np.linalg.norm(a - b))


def load_image(url):
    req_headers = {"User-Agent": "Mozilla/5.0"}
    request_obj = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(request_obj, timeout=15) as response:
        data = np.asarray(bytearray(response.read()), dtype=np.uint8)
    # IMREAD_COLOR EXIF rotation ko by default apply karta hai
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image


def resize_if_large(image):
    h, w = image.shape[:2]
    m = max(h, w)
    if m > MAX_SIDE:
        s = MAX_SIDE / m
        image = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return image


@app.get("/")
def root():
    return {"status": "Face Analysis API is running!"}


@app.post("/analyze-face")
async def analyze_face(req: FaceAnalysisRequest):
    try:
        image = load_image(req.image_url)
    except Exception as e:
        return {"error": f"Failed to download image from URL: {str(e)}"}

    if image is None:
        return {"error": "Invalid image format"}

    image = resize_if_large(image)
    h, w = image.shape[:2]
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(image_rgb)

    if not results.multi_face_landmarks:
        return {"error": "No face detected"}

    lm = results.multi_face_landmarks[0].landmark
    P = lambda i: to_px(lm[i], w, h)

    # ---- Key points (pixel space) ----
    top_forehead = P(10)
    chin = P(152)
    left_cheek = P(234)
    right_cheek = P(454)
    left_jaw = P(172)      # lower jaw (pehle 58 tha, bahut upar tha)
    right_jaw = P(397)     # (pehle 288)
    left_temple = P(103)
    right_temple = P(332)
    left_eye = (P(33) + P(133)) / 2    # left eye center
    right_eye = (P(263) + P(362)) / 2  # right eye center

    # ---- Head tilt (roll) correct karo ----
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    angle = math.atan2(dy, dx)  # radians
    cos_a, sin_a = math.cos(-angle), math.sin(-angle)
    center = (left_eye + right_eye) / 2

    def rot(p):
        v = p - center
        return np.array([v[0] * cos_a - v[1] * sin_a,
                         v[0] * sin_a + v[1] * cos_a])

    top_forehead, chin = rot(top_forehead), rot(chin)
    left_cheek, right_cheek = rot(left_cheek), rot(right_cheek)
    left_jaw, right_jaw = rot(left_jaw), rot(right_jaw)
    left_temple, right_temple = rot(left_temple), rot(right_temple)

    # ---- Hairline approx: mesh top (10) se thoda upar extend ----
    # Landmark 10 asli hairline nahi hai, isliye ~12% extra length
    raw_length = dist(top_forehead, chin)
    face_length = raw_length * 1.12

    face_width = dist(left_cheek, right_cheek)       # cheekbone width
    jaw_width = dist(left_jaw, right_jaw)
    forehead_width = dist(left_temple, right_temple)

    ratio = face_length / face_width if face_width > 0 else 1.0
    jaw_to_cheek = jaw_width / face_width if face_width > 0 else 1.0
    forehead_to_cheek = forehead_width / face_width if face_width > 0 else 1.0
    forehead_to_jaw = forehead_width / jaw_width if jaw_width > 0 else 1.0

    proportions_str = f"1 : {round(ratio, 1)}"

    # ---- Jawline type (lower jaw points ke hisaab se thresholds) ----
    if jaw_to_cheek > 0.80:
        jawline_type = "ANGULAR"
    elif jaw_to_cheek > 0.68:
        jawline_type = "STRUCTURED"
    else:
        jawline_type = "CURVED"

    # Pehle jaisa hi output format (same scale)
    length_val = f"{round((raw_length / max(h, w)) * 10, 1)}"

    # ---- Shape decision (koi gap nahi, order important hai) ----
    if ratio > 1.55:
        shape = "OBLONG SHAPE"
        desc = "Your face is noticeably longer than it is wide."
    elif forehead_to_cheek < 0.80 and forehead_to_jaw > 1.0 and jaw_to_cheek < 0.68:
        # chhota jaw + broad forehead = heart
        shape = "HEART SHAPE"
        desc = "Forehead is slightly broader, tapering into a delicate chin."
    elif forehead_to_cheek < 0.76 and jaw_to_cheek < 0.72:
        # cheekbones sabse wide, forehead aur jaw dono narrow = diamond
        shape = "DIAMOND SHAPE"
        desc = "Cheekbones are wide with a tapered forehead and jawline."
    elif ratio < 1.30 and jawline_type in ["ANGULAR", "STRUCTURED"]:
        shape = "SQUARE SHAPE"
        desc = "Your face has strong, sharp jawlines with balanced proportions."
    elif ratio < 1.30:
        shape = "ROUND SHAPE"
        desc = "Your face width and length are almost equal with soft angles."
    elif jawline_type in ["ANGULAR", "STRUCTURED"] and ratio < 1.42:
        shape = "SQUARE SHAPE"
        desc = "Your face has strong, sharp jawlines with balanced proportions."
    else:
        shape = "OVAL SHAPE"
        desc = "Your face length is slightly greater than width with softly curved lines"

    return {
        "detected_shape": shape,
        "shape_description": desc,
        "face_proportions": proportions_str,
        "jawline_type": jawline_type,
        "face_length": length_val
    }
