# Sadat Academy Intelligent Complaints & Routing System (M1 + M2)

An end-to-end, **100% self-hosted (offline-capable)** AI pipeline built for Egyptian university student complaints management (**Sadat Academy for Management Sciences**).

The system ingests unstructured, colloquial Egyptian Arabic student complaints, distills them into formal **Modern Standard Arabic (MSA)** executive summaries, evaluates their **urgency level**, and automatically routes each complaint to the appropriate university department — exposed via a **FastAPI** REST API and an academic RTL web portal.

---

## System Architecture

```mermaid
flowchart LR
    A["Student Complaint<br/>(Colloquial Egyptian Arabic)"] --> B["M1: Qwen 2.5 (1.5B-Instruct)<br/>+ Hybrid Priority Calibration"]
    B --> C["Formal MSA Summary<br/>+ Priority (عاجلة / متوسطة / عادية)"]
    C --> D["M2: SADAT LinearSVC<br/>(TF-IDF + Conservative Norm)"]
    D --> E["Recommended Department<br/>(1 of 5 Canonical Units)"]
    C --> F["Internal Referral Memo UI<br/>& REST API JSON"]
    E --> F
```

---

## Core Components

### 1. Model 1 (`M1`) — Summarization & Urgency Triage
* **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (open-weights, Apache 2.0, runs locally on CPU/GPU; downloads automatically from Hugging Face Hub on first startup).
* **Role:** Converts emotional or informal Egyptian Arabic grievances into concise, formal MSA administrative summaries (15–25 words) with zero hallucinations.
* **Hybrid Urgency Triage:** Classifies every complaint into one of three priority levels (`عاجلة` Urgent, `متوسطة` Medium, `عادية` Normal) combining LLM reasoning with domain-calibrated university emergency rules.
* **Why Qwen 2.5 over AraBART?** Empirical testing showed that fine-tuned `moussaKam/AraBART` (140M) suffered from severe news-corpus hallucinations on colloquial Egyptian Arabic, whereas `Qwen2.5-1.5B-Instruct` handles dialectal idioms cleanly.

### 2. Model 2 (`M2`) — Administrative Department Routing
* **Location:** `SADAT_M2_Integration_Only/`
* **Architecture:** Frozen Scikit-Learn pipeline (`e1_validation_model.joblib`, ~488 KB) using conservative Arabic normalization (`NFC`, tatweel removal), sublinear word n-gram TF-IDF `(1,2)`, and `LinearSVC (C=1.0)`.
* **Latency:** `< 5 ms` on CPU.
* **Canonical Departments (5 Classes):**
  1. `الدكتور المختص` (Course Instructor)
  2. `رئيس القسم المختص` (Department Head)
  3. `الكنترول` (Examination & Control Committee)
  4. `شئون الطلبة` (Student Affairs)
  5. `رعاية الشباب` (Youth Care & Student Activities)

### 3. Web Interface & REST API
* **Backend:** `app.py` (FastAPI + Uvicorn, CORS enabled).
* **Frontend:** `index.html` (lightweight, zero-dependency Arabic RTL academic portal generating printable internal referral memos with priority stamps).

---

## Project Structure

```text
.
├── app.py                                        # FastAPI server integrating M1 (Qwen 2.5) + M2 (LinearSVC)
├── index.html                                    # Academic RTL web portal (Internal Referral Memo UI)
├── requirements.txt                              # Python dependencies
├── SADAT_M2_Integration_Only/                    # Frozen Model 2 (M2) package
│   ├── artifacts/e1_validation_model.joblib      # Trained LinearSVC + TF-IDF model (488 KB)
│   ├── model_2/inference.py                      # Defensive prediction interface
│   ├── sadat_m2_preprocessing_v1.py              # Arabic conservative preprocessing
│   └── smoke_test.py                             # M2 sanity check
├── M1_SUMMARIZATION_DOCS.md                      # Technical documentation for M1
├── M2_ROUTING_DOCS.md                            # Technical documentation for M2
├── M1_Summarization_Technical_Documentation.docx # Illustrated Word report (M1)
├── M2_Routing_Classification_Documentation.docx  # Illustrated Word report (M2)
└── Training.Classification(1).csv                # Student complaints dataset (Train / Val / Test)
```

---

## Quick Start (Local)

### 1. Clone the repository & create a virtual environment
```bash
git clone https://github.com/sadeeq199/Sadat-Academy-AI-Models.git
cd Sadat-Academy-AI-Models
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate
```

### 2. Install dependencies
For **CPU-only** servers (recommended for lightweight cloud VMs like AWS EC2):
```bash
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt
```

### 3. Run the server
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
> **Note:** On the first run, `Qwen/Qwen2.5-1.5B-Instruct` (~3.09 GB) will be downloaded automatically from Hugging Face Hub and cached locally for offline use.

Open the portal in your browser at:
* **Web Portal:** `http://127.0.0.1:8000`
* **Swagger API Docs:** `http://127.0.0.1:8000/docs`

---

## REST API Usage

### `POST /api/summarize`

**Request:**
```json
{
  "complaint_text": "أنا خريج دور مايو وواقف على درجة واحدة في مادة التشريعات عشان أستلم الشهادة وأقدم في التجنيد قبل ما الميعاد يقفل بكرة، وموظف الكنترول رافض يطبق الرأفة."
}
```

**Response (`200 OK`):**
```json
{
  "summary": "المطالبة بتطبيق قواعد الرأفة اللائحية لاجتياز مادة التشريعات واستلام شهادة التخرج للالتحاق بالتجنيد.",
  "department": "الكنترول",
  "priority": "عاجلة",
  "original_text": "أنا خريج دور مايو وواقف على درجة واحدة...",
  "status": "success"
}
```

---

## Cloud Deployment (AWS EC2)

Recommended minimum instance specs: **2 vCPUs, 8 GB RAM, 30 GB EBS** (e.g., `m7i-flex.large` or `t3.large`, Ubuntu 24.04 LTS) with inbound TCP port `8000` open.

To keep the service running automatically across reboots, configure a `systemd` unit (`/etc/systemd/system/sadat-ai.service`):
```ini
[Unit]
Description=Sadat University Complaints AI Service (M1 + M2)
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu
Environment=PATH=/home/ubuntu/venv/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/home/ubuntu/venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

---

## Documentation
* [Model 1 (M1) Technical Documentation](M1_SUMMARIZATION_DOCS.md)
* [Model 2 (M2) Technical Documentation](M2_ROUTING_DOCS.md)
