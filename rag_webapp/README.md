# RAG Web App — Flask Deployment
### Full-stack RAG system with Q&A + Evaluation UI
### 100% Free · No credit card · Runs locally on Windows 11

---

## Project Structure

```
rag_webapp/
├── app.py               ← Flask backend (RAG pipeline + API routes)
├── requirements.txt     ← Python dependencies
├── README.md            ← This file
└── templates/
    └── index.html       ← Full frontend (white, Times New Roman)
```

---

## Setup & Run (Windows 11 PowerShell)

### Step 1 — Go to project folder
```powershell
cd C:\Users\palla\Desktop\RAG_Assignment\rag_webapp
```

### Step 2 — Activate your virtual environment
```powershell
..\venv\Scripts\Activate.ps1
```

### Step 3 — Install dependencies
```powershell
pip install flask groq sentence-transformers numpy
```

### Step 4 — Set your Groq API key
```powershell
$env:GROQ_API_KEY = "gsk_your_real_key_here"
```

### Step 5 — Run the app
```powershell
python app.py
```

### Step 6 — Open in browser
Visit 👉 http://localhost:5000

---

## What You'll See

- **Hero section** — pipeline overview (Chunk → Embed → Retrieve → Generate → Evaluate)
- **Q&A Panel** — type any question, get a grounded answer with source citations
- **Sample questions** — click to auto-fill common questions
- **System config sidebar** — shows model, chunk size, top-k settings
- **Knowledge base sidebar** — lists all 5 loaded documents
- **Evaluation Suite** — click "Run Evaluation" to score all 5 golden questions live
- **Metric cards** — animated score bars for Faithfulness, Relevancy, Recall, Overall
- **Results table** — per-question breakdown with judge reasoning

---

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET  | `/`            | Main web page |
| POST | `/api/ask`     | Ask a question → returns answer + sources |
| POST | `/api/evaluate`| Run full eval suite → returns scores |

### Example API call
```python
import requests
res = requests.post("http://localhost:5000/api/ask",
                    json={"question": "What is RAG?"})
print(res.json())
# {"answer": "...", "sources": [{"source": "...", "score": 0.82, "snippet": "..."}]}
```

---

## Stopping the Server
Press `Ctrl + C` in PowerShell to stop.

---

## Common Errors

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: flask` | Run `pip install flask` |
| `❌ Set GROQ_API_KEY` | Run `$env:GROQ_API_KEY = "gsk_..."` |
| Port already in use | Change `port=5000` to `port=5001` in app.py |
| Slow first load | Normal — sentence-transformers loads model on startup (~5 sec) |
