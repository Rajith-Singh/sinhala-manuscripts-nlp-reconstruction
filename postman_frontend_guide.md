# Sinhala NLP Pipeline – Postman & Frontend Guide

## Overview
This guide shows how to expose the four pipeline modules as a **FastAPI** REST service and then consume the service from **Postman** and a simple **HTML/JavaScript** frontend.

---

## 1️⃣ Set up the FastAPI backend

1. **Create a new folder** `api/` inside the project root.
2. Inside `api/` create three files:
   - `app.py` – the FastAPI application.
   - `requirements.txt` – Python dependencies.
   - `Dockerfile` – optional containerisation (useful for deployment).

### `api/requirements.txt`
```text
fastapi==0.112.0
uvicorn[standard]==0.30.1
pydantic==2.8.2
# Install the pipeline’s own requirements (already in root requirements.txt)
# You can also `pip install -r ../requirements.txt` when building the image.
```

### `api/app.py`
```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import subprocess
import json
import os

app = FastAPI(title="Sinhala NLP Pipeline API")

# Helper to run a script and capture its JSON output
def run_script(command: List[str]) -> Dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        # Most scripts print a JSON representation of the result at the end.
        # If they output plain text, you can wrap it in a dict manually.
        return json.loads(result.stdout)
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=e.stderr.strip())
    except json.JSONDecodeError:
        # Fallback – just return raw stdout
        return {"output": result.stdout.strip()}

# ---------- Request models ----------
class EmptyPayload(BaseModel):
    pass

# ---------- Endpoints ----------
@app.post("/preprocess")
def run_preprocess(_: EmptyPayload):
    """Runs `scripts/run_module1.py` – dictionary Trie generation & synthetic data creation."""
    return run_script(["python", "scripts/run_module1.py"])

@app.post("/train_segmentation")
def train_segmentation(payload: Dict[str, Any] = {}):
    """Runs `scripts/run_module2.py`. Accepts optional `--epochs` via payload (default 3)."""
    epochs = payload.get("epochs", 3)
    return run_script(["python", "scripts/run_module2.py", "--epochs", str(epochs)])

@app.post("/train_models")
def train_models(_: EmptyPayload):
    """Runs `scripts/train_pipeline.py` – Word2Vec, TF‑IDF, POS tagger training."""
    return run_script(["python", "scripts/train_pipeline.py"])

@app.post("/evaluate")
def evaluate(_: EmptyPayload):
    """Runs `scripts/evaluate_pipeline.py` and returns the evaluation summary."""
    return run_script(["python", "scripts/evaluate_pipeline.py"])

@app.post("/analyze")
def analyze(payload: Dict[str, Any]):
    """Runs the end‑to‑end analyzer (`scripts/run_end_to_end.py`).
    Expected payload:
    ```json
    {"text": "your query with [MASK] or ▁▁ markers"}
    ```"""
    text = payload.get("text")
    if not text:
        raise HTTPException(status_code=400, detail="'text' field is required")
    # Write the text to a temporary file so the script can read it
    import tempfile, pathlib
    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".txt") as tf:
        tf.write(text)
        temp_path = tf.name
    result = run_script(["python", "scripts/evaluate_pipeline.py", "--input", temp_path])
    os.unlink(temp_path)
    return result
```

### Run locally (development)
```bash
cd api
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```
The service will be reachable at `http://127.0.0.1:8000`.

---

## 2️⃣ Using Postman

1. **Create a new Postman collection** (or import the provided JSON).
2. **Set the environment variable** `BASE_URL = http://127.0.0.1:8000`.
3. **Add the following requests** (all `POST` with `application/json` body):
   - **Preprocess** – `{{BASE_URL}}/preprocess`
   - **Train Segmentation** – `{{BASE_URL}}/train_segmentation`
       ```json
       {"epochs": 5}
       ```
   - **Train Models** – `{{BASE_URL}}/train_models`
   - **Evaluate** – `{{BASE_URL}}/evaluate`
   - **Analyze** – `{{BASE_URL}}/analyze`
       ```json
       {"text": "ශාක්‍ය [MASK] තිලකවූ පරදුක්ඛ දුක්ඛිතවූ"}
       ```
4. **Send** each request and inspect the **`Response`** tab – you will see the JSON output produced by the script.
5. **Save the collection** as `Sinhala_NLP_Pipeline.postman_collection.json` (the file is also generated in the repo – see step 4).

---

## 3️⃣ Frontend – Vanilla JavaScript example
Create a simple HTML page (`frontend/index.html`) that calls the API with `fetch`.

### `frontend/index.html`
```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Sinhala NLP Pipeline Demo</title>
  <style>
    body {font-family: Arial, sans-serif; margin: 2rem; background: #f9f9f9;}
    .section {margin-bottom: 2rem;}
    textarea {width: 100%; height: 80px;}
    pre {background:#eee; padding:1rem; overflow:auto;}
  </style>
</head>
<body>
  <h1>Sinhala NLP Pipeline – Web UI</h1>

  <div class="section">
    <h2>1️⃣ Analyse a sentence</h2>
    <textarea id="inputText" placeholder="Enter text with [MASK] or ▁▁ markers"></textarea><br/>
    <button id="runBtn">Run Analyzer</button>
    <pre id="result"></pre>
  </div>

  <script>
    const baseUrl = "http://127.0.0.1:8000"; // adjust if you run elsewhere

    document.getElementById('runBtn').addEventListener('click', async () => {
      const txt = document.getElementById('inputText').value.trim();
      if (!txt) return alert('Enter some text');
      const resp = await fetch(`${baseUrl}/analyze`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text: txt})
      });
      const data = await resp.json();
      document.getElementById('result').textContent = JSON.stringify(data, null, 2);
    });
  </script>
</body>
</html>
```
Open the file in a browser (`open frontend/index.html` on mac) and click **Run Analyzer** – the panel will display the full JSON result.

### Additional UI snippets (optional)
* **Preprocess button** – call `/preprocess`.
* **Train button** – call `/train_segmentation` with a selectable epoch dropdown.
* **Evaluation button** – call `/evaluate` and render the summary chart.
All of these are simple `fetch` calls similar to the example above.

---

## 4️⃣ Generated supporting files (already in the repo)
| File | Purpose |
|------|---------|
| `api/postman_collection.json` | Ready‑to‑import Postman collection with the five endpoints. |
| `frontend/index.html` | Minimal UI showcasing the `/analyze` request. |
| `api/Dockerfile` | Build a container (`docker build -t sinhala-nlp-api .`) and run (`docker run -p 8000:8000 sinhala-nlp-api`). |

---

## 5️⃣ Verification checklist
1. **Run the API** (`uvicorn app:app …`).
2. **Import the Postman collection** and get a **200** response for each request.
3. **Open `frontend/index.html`** in a browser, type a query, and confirm the JSON output appears.
4. (Optional) **Docker** – `docker build` → `docker run` and repeat steps 2‑3 against `http://localhost:8000`.

---

## 6️⃣ Next steps (optional extensions)
* Add **authentication** (API keys) and secure the endpoints.
* Create a **React** or **Vue** SPA for richer UI.
* Persist results in a lightweight SQLite DB for later retrieval.

---

*Prepared by the Antigravity IDE assistant.*
