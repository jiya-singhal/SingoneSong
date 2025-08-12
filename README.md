#  Audio Feature Extraction & Mood-based Search API

##  Overview

This project implements a **FastAPI-based audio analysis service** that:

1. **Uploads audio files** and extracts relevant features.
2. **Performs similarity search** based on extracted features.
3. **Supports mood-based natural language search** (bonus).
4. Provides a **REST API** for easy integration.

It is designed for music or audio datasets where quick retrieval and mood-based search are important.

---

## 🚀 Features Implemented

### **Core Requirements**

* **Audio Upload & Storage**

  * Endpoint to upload audio files.
  * Stores files locally for processing.

* **Audio Feature Extraction**

  * Uses `librosa` to extract features like tempo, spectral centroid, zero-crossing rate, etc.
  * Features are stored in memory for quick search.

* **Similarity Search**

  * Finds top-N most similar tracks based on extracted features.
  * Uses Euclidean distance for comparison.

* **FastAPI Endpoints**

  * `/upload` → Upload and process audio.
  * `/search/similar` → Retrieve most similar tracks given a track ID.

---

### **Bonus Feature Implemented**

***(Implements Bonus Option A: Natural Language Search from the assignment requirements.)***

#### **Mood-based Natural Language Search**

* **Endpoint:** `/audio/search/mood?query=...`
* Accepts queries like:

  * `"slow and mellow"`
  * `"fast and energetic"`
  * `"upbeat and bright"`
* **Implementation:**

  * Maps extracted audio features to descriptive mood labels (e.g., tempo < 80 → "slow").
  * Parses the natural language query and ranks tracks based on how closely they match the described mood.

---


## **2. Feature Implementation Mapping**

| **Requirement**                                      | **Status** | **Details**                                                                                                             |
| ---------------------------------------------------- | ---------- | ----------------------------------------------------------------------------------------------------------------------- |
| **POST `/audio/upload`** to accept `.mp3` and `.wav` | ✅          | Accepts `multipart/form-data` with `file`, `title`, and `tags`. Saves file to `storage/` and stores metadata in SQLite. |
| Extract **Tempo (BPM)**                              | ✅          | Extracted using `librosa.beat.tempo`.                                                                                   |
| Extract **Spectral Centroid**                        | ✅          | Represents average pitch/brightness.                                                                                    |
| Extract **RMS (Energy)**                             | ✅          | Average root mean square energy of audio signal.                                                                        |
| Extract **Duration**                                 | ✅          | Computed via `librosa.get_duration`.                                                                                    |
| Extract **Zero Crossing Rate**                       | ✅          | Measures noisiness / percussive activity.                                                                               |
| Extract **Spectral Rolloff**                         | ✅          | Represents frequency below which a percentage of spectral energy is concentrated.                                       |
| Store features in database                           | ✅          | Stored as JSON in SQLite.                                                                                               |
| Return features in response                          | ✅          | Returns `{audio_id, features}` JSON.                                                                                    |
| **POST `/audio/search/by_audio`**                    | ✅          | Given an `audio_id`, computes similarity to stored tracks. Supports `cosine` or `euclidean` distance.                   |
| **POST `/audio/search/text`**                        | ✅          | Search by `title` or `tags` (case-insensitive).                                                                         |
| Return similarity scores in results                  | ✅          | Sorted descending by similarity.                                                                                        |

---

## **3. Extra Features Implemented**

* Implemented two separate similarity search modes:

   - By audio ID (/by_audio)
   - By feature ranges (/by_ranges)
       → The assignment only required one search method, but you built both.

* Result limiting to top 5 automatically.

* Normalization of feature vectors before similarity computation for fair comparison.

* Dynamic range parsing in /by_ranges.

* Collision-safe file saving (avoids overwriting uploads by appending index).

---

### **Bonus Feature Not Implemented (Yet)**

* **Improved Feature Extraction with Pre-trained Embeddings** (Option B)

  * No use of PANNs, OpenL3, MusiCNN, or MFCC-based embeddings.
  * Current feature extraction uses basic `librosa` features only.

---

## 📂 Project Structure

```
.
audio-search-api/
├─ app/
│  ├─ main.py           # FastAPI app, routes
│  ├─ db.py             # SQLite helper 
│  ├─ models.py         # Pydantic models + DB schema helpers
│  ├─ features.py       # librosa feature extraction utilities
│  ├─ utils.py          # normalization, similarity helpers
|  ├─ mood.py           # Bonus mood-based search implementation
│  └─ storage/          # saved audio files (created at runtime)
├─ requirements.txt
└─ README.md

```

---

## ⚙️ Setup & Installation

### **1️⃣ Clone the Repository**

```bash
git clone <repo-url>
cd <repo-folder>
```

### **2️⃣ Create Virtual Environment**

```bash
python -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows
```

### **3️⃣ Install Dependencies**

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Application

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Access the API docs:

```
http://127.0.0.1:8000/docs
```

---

## 📌 API Endpoints

### **1. Upload Audio**

`POST /audio/upload`
Uploads an audio file and extracts its features.

```bash
curl -X POST "http://127.0.0.1:8000/audio/upload" \
  -F "file=@/path/to/file.wav" \
  -F "title=Test Song" \
  -F "tags=pop,energetic"
```
---

### **2. Search by audio ID**

`POST /audio/search/by_audio`
 find similar to an existing audio_id

```bash
curl -X POST "http://127.0.0.1:8000/audio/search/by_audio" \
  -H "Content-Type: application/json" \
  -d '{"audio_id": 1, "method": "cosine"}'
```
---

### **3. Search by feature ranges**

`POST /audio/search/by_ranges`
find matches based on tempo/rms ranges

```bash
curl -X POST "http://127.0.0.1:8000/audio/search/by_ranges" \
  -H "Content-Type: application/json" \
  -d '{"ranges": {"tempo": "100-140", "rms": "0.01-0.05"}, "method": "cosine"}'

```
---


### **4. Search by text**

`GET /audio/search/text`
search in title/tags

```bash
curl "http://127.0.0.1:8000/audio/search/text?query=energetic"

```
---

### **5. Mood-Based Search (Bonus)**

`GET /audio/search/mood`
Searches existing audio files for tracks matching a natural language mood description.

```bash
curl "http://127.0.0.1:8000/audio/search/mood?query=slow%20and%20mellow"

```

---
## API Testing Screenshots

Testing was done via Swagger UI at http://127.0.0.1:8001/docs using sample audio files from the test-songs folder (e.g., blues.00000.wav, classical.00001.wav, etc.). Each endpoint was tested with valid inputs and verified against the expected responses.

**1. Upload Audio**
![Upload Audio](screenshots/upload.png)

**2. Search by Audio**
![Search By Audio](screenshots/search_by_audio.png)

**3. Search by Feature Ranges**
![Search By Ranges](screenshots/range.png)

**4. Search by Text**
![Text Search](screenshots/text.png)

**5. Search by Mood**
![Search By Mood](screenshots/mood.png)



---

## ✅ Summary of Implementation

| Feature                               | Implemented? |
| ------------------------------------- | ------------ |
| Audio Upload                          | ✅            |
| Feature Extraction                    | ✅            |
| Similarity Search                     | ✅            |
| Mood-based Search (Bonus A)           | ✅            |
| Advanced Feature Extraction (Bonus B) | ❌            |

---
Got it — here’s your README with the **Design Decisions** section cleanly integrated right before “📌 Possible Improvements” so it flows naturally.

---

## **Design Decisions**

### 1. **Similarity Measure – Cosine Similarity**

Similarity Measure: Cosine similarity is used by default because it measures the angle between vectors and is robust to differences in magnitude, which is ideal for comparing audio feature patterns regardless of their scale.
The system also supports Euclidean distance for cases where absolute differences in feature values are important. This dual approach allows flexibility depending on the search context.

---

### 2. **Data Normalization**

* **Approach:** Applied **Min-Max Scaling** to features and converted vectors to **unit length** before similarity comparison.
* **Why:**

  * Prevents features with larger numeric ranges from dominating similarity scores.
  * Keeps all features comparable on the same scale.
* **Benefit:** More balanced and accurate similarity rankings.

---

### 3. **Mood Search Mapping**

* **Approach:** Extracted numerical features (e.g., tempo, RMS energy, spectral centroid) and mapped them to qualitative descriptors (*slow, mellow, energetic, bright*).
* **Why:** Allows searching in a more human-friendly way, matching natural language queries.
* **Benefit:** Enhances discoverability by aligning with how listeners describe music.

---

### 4. **Feature Extraction Choices**

* **Used:** Tempo, RMS, Spectral Centroid, Zero-Crossing Rate, Spectral Rolloff, Duration.
* **Why:** These cover rhythm, energy, timbre, and harmonic content — enough to create a meaningful audio “fingerprint” without requiring large ML models.
* **Benefit:** Lightweight but effective for small to medium datasets.

---

### 5. **File Handling**

* **Approach:** Used collision-safe naming for uploaded files (auto-appending an index if the filename exists).
* **Why:** Prevents accidental overwriting of existing uploads during testing and production.

---

## 📌 Possible Improvements

* Implement **embedding-based features** for richer similarity search.
* Add **database storage** for large-scale datasets.
* Improve **mood mapping** with ML-based classifiers.

---
## References

- [FastAPI Documentation](https://fastapi.tiangolo.com/) – for building the REST API and interactive Swagger UI.
- [Librosa Documentation](https://librosa.org/doc/latest/index.html) – for audio feature extraction (tempo, spectral features, etc.).
- [scikit-learn Documentation](https://scikit-learn.org/stable/modules/metrics.html) – for cosine similarity and Euclidean distance utilities.
- [GTZAN Dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) - for sample dataset
- [SQLite Documentation](https://www.sqlite.org/docs.html) – for database design and querying.
- [Pydub Documentation](https://pydub.com/) – for handling and converting audio formats.

