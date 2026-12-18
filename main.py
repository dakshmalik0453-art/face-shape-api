import os
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API_KEY env var set hai to hi check hoga. Set nahi hai to open rahega (testing ke liye)
API_KEY = os.environ.get("API_KEY")


def verify(x_api_key: str = Header(None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
)

MAX_SIDE = 1280

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
        379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
        234, 127, 162, 21, 54, 103, 67, 109]

FEATURES = ["r", "fh", "jw", "ch"]

PROTOTYPES = {
    "OVAL":    {"r": 1.45, "fh": 0.82, "jw": 0.72, "ch": 0.42},
    "ROUND":   {"r": 1.25, "fh": 0.84, "jw": 0.78, "ch": 0.50},
    "SQUARE":  {"r": 1.28, "fh": 0.86, "jw": 0.88, "ch": 0.58},
    "OBLONG":  {"r": 1.65, "fh": 0.84, "jw": 0.78, "ch": 0.46},
    "HEART":   {"r": 1.42, "fh": 0.88, "jw": 0.66, "ch": 0.34},
    "DIAMOND": {"r": 1.45, "fh": 0.72, "jw": 0.68, "ch": 0.38},
}
SIGMAS = {"r": 0.10, "fh": 0.06, "jw": 0.06, "ch": 0.06}

JAW_ANGULAR = 0.84
JAW_STRUCTURED = 0.74

DESCRIPTIONS = {
    "OVAL": "Your face length is slightly greater than width with softly curved lines",
    "ROUND": "Your face width and length are almost equal with soft angles.",
    "SQUARE": "Your face has strong, sharp jawlines with balanced proportions.",
    "OBLONG": "Your face is noticeably longer than it is wide.",
    "HEART": "Forehead is slightly broader, tapering into a delicate chin.",
    "DIAMOND": "Cheekbones are wide with a tapered forehead and jawline.",
}


class FaceAnalysisRequest(BaseModel):
    image_url: str


def load_image(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = np.asarray(bytearray(resp.read()), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def resize_if_large(image):
    h, w = image.shape[:2]
    m = max(h, w)
    if m > MAX_SIDE:
        s = MAX_SIDE / m
        image = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return image


def width_at(poly, y):
    xs = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 <= y < y2) or (y2 <= y < y1):
            t = (y - y1) / (y2 - y1)
            xs.append(x1 + t * (x2 - x1))
    return (max(xs) - min(xs)) if len(xs) >= 2 else 0.0


def extract_features(image):
    image = resize_if_large(image)
    h, w = image.shape[:2]
    res = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None

    lm = res.multi_face_landmarks[0].landmark
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lm])

    # 3D frontalization
    xa = pts[454] - pts[234]
    xa /= np.linalg.norm(xa)
    up = pts[10] - pts[152]
    ya = up - np.dot(up, xa) * xa
    ya /= np.linalg.norm(ya)
    c = (pts[234] + pts[454]) / 2
    rel = pts - c
    F = np.stack([rel @ xa, rel @ ya], axis=1)
    Y = F[:, 1]

    # Hairline estimate (facial thirds)
    Yc, Yg, Ys = Y[152], Y[9], Y[2]
    mid = Yg - Ys
    lower = Ys - Yc
    if mid <= 0 or lower <= 0:
        return None
    upper = 0.5 * (mid + lower)
    top = max(Yg + upper, Y[10])
    L = top - Yc

    poly = F[OVAL]

    def W(f):
        return width_at(poly, Yc + f * L)

    cheek_w = max(W(f) for f in np.arange(0.45, 0.71, 0.025))
    if cheek_w <= 0:
        return None

    f10 = (Y[10] - Yc) / L
    fore_f = min(0.80, f10 - 0.04)

    fore_w = W(fore_f)
    jaw_w = W(0.25)
    chin_w = W(0.10)

    nose = pts[1][:2]
    d1 = np.linalg.norm(nose - pts[234][:2])
    d2 = np.linalg.norm(nose - pts[454][:2])
    asym = abs(d1 - d2) / (d1 + d2)

    return {
        "r": L / cheek_w,
        "fh": fore_w / cheek_w,
        "jw": jaw_w / cheek_w,
        "ch": chin_w / cheek_w,
        "length_norm": abs(Y[10] - Yc) / max(h, w) * 10,
        "asym": asym,
    }


def classify(feat):
    scores = {}
    for name, proto in PROTOTYPES.items():
        scores[name] = sum(((feat[k] - proto[k]) / SIGMAS[k]) ** 2 for k in FEATURES)
    ranked = sorted(scores.items(), key=lambda x: x[1])
    return ranked[0][0], ranked


@app.get("/")
def root():
    return {"status": "Face Analysis API is running!"}


@app.post("/analyze-face", dependencies=[Depends(verify)])
async def analyze_face(req: FaceAnalysisRequest):
    try:
        image = load_image(req.image_url)
    except Exception as e:
        return {"error": f"Failed to download image from URL: {str(e)}"}

    if image is None:
        return {"error": "Invalid image format"}

    feat = extract_features(image)
    if feat is None:
        return {"error": "No face detected"}

    shape_key, ranked = classify(feat)

    if feat["jw"] > JAW_ANGULAR:
        jawline_type = "ANGULAR"
    elif feat["jw"] > JAW_STRUCTURED:
        jawline_type = "STRUCTURED"
    else:
        jawline_type = "CURVED"

    return {
        "detected_shape": f"{shape_key} SHAPE",
        "shape_description": DESCRIPTIONS[shape_key],
        "face_proportions": f"1 : {round(feat['r'], 1)}",
        "jawline_type": jawline_type,
        "face_length": f"{round(feat['length_norm'], 1)}",
        "debug": {
            **{k: round(float(feat[k]), 3) for k in FEATURES + ["asym"]},
            "top2": [ranked[0][0], ranked[1][0]],
            "scores": [round(ranked[0][1], 2), round(ranked[1][1], 2)],
        },
    }
