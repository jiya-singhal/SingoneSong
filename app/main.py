# fastAPI app + routes
import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from .db import SessionLocal, init_db, Audio
from .features import extract_features
from .utils import FEATURE_KEYS, row_to_vector, normalize_matrix, cosine_sim, euclidean_dist
from .models import UploadResponse, SearchByRangeRequest, SearchByAudioRequest, SearchResultItem
import shutil
import numpy as np
from .mood import describe_audio

app = FastAPI(title="Audio Feature Extraction & Search API")
BASE_STORAGE = "./app/storage"
os.makedirs(BASE_STORAGE, exist_ok=True)
init_db()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/audio/upload")
async def upload_audio(
    file: UploadFile = File(...),
    title: str = Form(""),
    tags: str = Form(""),  
):
    # validation
    if not (file.filename.endswith(".wav") or file.filename.endswith(".mp3")):
        raise HTTPException(status_code=400, detail="Only .wav and .mp3 supported")

    save_path = os.path.join(BASE_STORAGE, file.filename)
    # append index if exists
    base, ext = os.path.splitext(save_path)
    idx = 1
    while os.path.exists(save_path):
        save_path = f"{base}_{idx}{ext}"
        idx += 1

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # extracting features
    feats = extract_features(save_path)

    # metadata -> DB
    db = next(get_db())
    audio_row = Audio(
        file_path=save_path,
        title=title,
        tags=tags,
        tempo=feats["tempo"],
        spectral_centroid=feats["spectral_centroid"],
        rms=feats["rms"],
        duration=feats["duration"],
        zcr=feats["zcr"],
        rolloff=feats["rolloff"],
        meta=str({"source_filename": file.filename}),
    )
    db.add(audio_row)
    db.commit()
    db.refresh(audio_row)

    return UploadResponse(audio_id=audio_row.id, features=feats)


@app.post("/audio/search/by_audio")
def search_by_audio(req: SearchByAudioRequest):
    db = next(get_db())
    target = db.query(Audio).filter(Audio.id == req.audio_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="audio_id not found")

    # load all audios
    all_rows = db.query(Audio).filter(Audio.id != req.audio_id).all()
    if len(all_rows) == 0:
        return {"results": []}

    # feature matrix
    vectors = np.vstack([row_to_vector(r) for r in all_rows])
    target_vec = row_to_vector(target)

    # normalize
    Xn, means, stds = normalize_matrix(vectors)
    t_n = (target_vec - means) / stds

    if req.method == "euclidean":
        dists = euclidean_dist(t_n, Xn)
        idxs = np.argsort(dists)[:5]
        results = []
        for i in idxs:
            r = all_rows[i]
            results.append({
                "audio_id": r.id,
                "title": r.title,
                "tags": r.tags,
                "similarity": float(dists[i])  # lower = more similar
            })
        return {"results": results}
    else:
        sims = cosine_sim(t_n, Xn)
        idxs = np.argsort(-sims)[:5]
        results = []
        for i in idxs:
            r = all_rows[i]
            results.append({
                "audio_id": r.id,
                "title": r.title,
                "tags": r.tags,
                "similarity": float(sims[i])  # higher = more similar (1 is identical)
            })
        return {"results": results}


@app.post("/audio/search/by_ranges")
def search_by_ranges(req: SearchByRangeRequest):
    """
    req.ranges example: {"tempo": "100-140", "rms": "0.01-0.1"}
    """
    db = next(get_db())
    # filter rows by provided ranges first
    query = db.query(Audio)
    for k, rng in req.ranges.items():
        if k not in FEATURE_KEYS:
            continue
        try:
            lo, hi = [float(x) for x in rng.split("-")]
        except:
            continue
        col = getattr(Audio, k)
        query = query.filter(col >= lo, col <= hi)

    candidates = query.all()
    if not candidates:
        return {"results": []}


    candidate_matrix = np.vstack([row_to_vector(r) for r in candidates])
    query_vec = []
    means = np.mean(candidate_matrix, axis=0)
    for i, key in enumerate(FEATURE_KEYS):
        if key in req.ranges:
            lo, hi = [float(x) for x in req.ranges[key].split("-")]
            query_vec.append((lo + hi) / 2.0)
        else:
            query_vec.append(means[i])
    query_vec = np.array(query_vec)

    Xn, m, s = normalize_matrix(candidate_matrix)
    qn = (query_vec - m) / s
    if req.method == "euclidean":
        dists = euclidean_dist(qn, Xn)
        idxs = np.argsort(dists)[:5]
        res = []
        for i in idxs:
            r = candidates[i]
            res.append({"audio_id": r.id, "title": r.title, "tags": r.tags, "similarity": float(dists[i])})
        return {"results": res}
    else:
        sims = cosine_sim(qn, Xn)
        idxs = np.argsort(-sims)[:5]
        res = []
        for i in idxs:
            r = candidates[i]
            res.append({"audio_id": r.id, "title": r.title, "tags": r.tags, "similarity": float(sims[i])})
        return {"results": res}


@app.get("/audio/search/text")
def text_search(query: str):
    db = next(get_db())
    q = f"%{query}%"
    # simple search in title or tags
    rows = db.query(Audio).filter((Audio.title.ilike(q)) | (Audio.tags.ilike(q))).all()
    # naive ranking: how many fields matched, 
    # fallback: none => return top 10 by arbitrary id
    results = []
    for r in rows:
        score = 0
        if query.lower() in (r.title or "").lower():
            score += 2
        if query.lower() in (r.tags or "").lower():
            score += 1
        results.append((score, r))
    results.sort(key=lambda x: -x[0])
    out = [{"audio_id": r.id, "title": r.title, "tags": r.tags, "score": s} for s, r in results]
    return {"results": out}


@app.get("/audio/search/mood")
def search_by_mood(query: str):
    """
    Example queries: 'slow and mellow', 'fast and energetic', 'bright warm'
    """
    db = next(get_db())
    words = set(query.lower().split())

    matches = []
    for row in db.query(Audio).all():
        feats = {
            "tempo": row.tempo,
            "spectral_centroid": row.spectral_centroid,
            "rms": row.rms
        }
        labels = describe_audio(feats)
        label_set = set(labels)
        score = len(words & label_set)
        if score > 0:
            matches.append({"audio_id": row.id, "title": row.title, "tags": row.tags, "labels": labels, "score": score})

    # Sort by score descending
    matches.sort(key=lambda x: -x["score"])
    return {"results": matches}
