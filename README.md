# RecallAI: Gamified Active Recall Study Companion

RecallAI is a single-page active recall study tool that extracts question flashcards from study paragraphs and grades user-typed recall answers semantically.

It uses **T5-small** for generating summary questions and **BERT-base-uncased** to grade the accuracy of user-typed recall answers against the generated reference.

---

## 📋 Prerequisites

| Method | Requirements |
|---|---|
| **Local (uv)** | [Python 3.12+](https://www.python.org/downloads/), [uv](https://github.com/astral-sh/uv) |
| **Local (pip)** | [Python 3.12+](https://www.python.org/downloads/), pip |
| **Docker** | [Docker Engine 20.10+](https://docs.docker.com/engine/install/) |
| **Docker Compose** | [Docker Engine 20.10+](https://docs.docker.com/engine/install/), [Docker Compose V2](https://docs.docker.com/compose/install/) |

> **Note:** The first run (any method) will download the T5-small and BERT-base-uncased models (~1 GB total). Subsequent runs use the cached models.

---

## 🚀 Running Locally (Without Docker)

### Option A — Using `uv` (Recommended)

[uv](https://github.com/astral-sh/uv) reads the inline PEP 723 metadata in `app.py` and automatically installs all dependencies in an isolated environment.

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Run the app — uv handles everything
uv run app.py
```

### Option B — Using `pip` + Virtual Environment

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows (PowerShell)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python app.py
```

### Accessing the App

Once the server starts, open your browser and navigate to:

👉 **[http://127.0.0.1:8008](http://127.0.0.1:8008)**

> **Tip:** To make the server accessible on your local network, set the `HOST` environment variable:
> ```bash
> HOST=0.0.0.0 python app.py           # or
> HOST=0.0.0.0 uv run app.py
> ```

---

## 🐳 Running with Docker (Without Compose)

Hugging Face models are pre-cached during the image build stage, so the container starts instantly and can run fully offline.

### 1. Build the Docker Image

```bash
docker build -t recall-ai .
```

> **Note:** The first build will take several minutes as it downloads Python packages and ML models (~5–6 GB image). Subsequent builds are fast due to Docker layer caching.

### 2. Run the Container

```bash
docker run -d --name recall-ai-app -p 8008:8008 recall-ai
```

| Flag | Purpose |
|---|---|
| `-d` | Run the container in detached (background) mode |
| `--name recall-ai-app` | Assign a human-readable container name |
| `-p 8008:8008` | Map host port 8008 to container port 8008 |

### 3. Verify the Container is Running

```bash
# Check container status
docker ps

# Check health status
docker inspect --format='{{.State.Health.Status}}' recall-ai-app

# View live logs
docker logs -f recall-ai-app
```

### 4. Access the App

👉 **[http://localhost:8008](http://localhost:8008)**

### 5. Stop and Remove the Container

```bash
# Stop the container
docker stop recall-ai-app

# Remove the container
docker rm recall-ai-app
```

### Rebuilding After Code Changes

```bash
docker build -t recall-ai .
docker stop recall-ai-app && docker rm recall-ai-app
docker run -d --name recall-ai-app -p 8008:8008 recall-ai
```

---

## 🎛️ Running with Docker Compose

Docker Compose simplifies multi-step Docker commands into a single workflow.

### Start the Service

```bash
# Build and start (foreground — logs visible in terminal)
docker compose up --build

# Or run in detached (background) mode
docker compose up --build -d
```

### View Logs (Detached Mode)

```bash
docker compose logs -f
```

### Stop the Service

```bash
# Stop containers (preserves them for restart)
docker compose stop

# Stop and remove containers + networks
docker compose down
```

### Restart After Code Changes

```bash
docker compose up --build -d
```

### Access the App

👉 **[http://localhost:8008](http://localhost:8008)**

---

## 📂 Project Structure

```
RecallAI/
├── app.py                 # FastAPI application (backend + model inference)
├── static/
│   └── index.html         # Single-page frontend
├── requirements.txt       # Pinned Python dependencies
├── Dockerfile             # Multi-stage container build
├── docker-compose.yml     # Compose orchestration config
├── .dockerignore          # Files excluded from Docker build context
└── README.md              # This file
```

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HOST` | `127.0.0.1` (local) / `0.0.0.0` (Docker) | Server bind address |
| `PORT` | `8008` | Server port |

---

## 🧠 How It Works

1. **Paste your notes** into the input area.
2. **Generate flashcards** — T5-small summarizes each paragraph into a question + reference answer.
3. **Test your recall** — Type your answer from memory.
4. **Get graded** — BERT-base computes cosine similarity between your answer embedding and the reference, producing a score and feedback.

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---|---|
| Port 8008 already in use | Use a different port: `PORT=9000 python app.py` and `-p 9000:9000` for Docker |
| Docker build fails on `torch` | Ensure you have at least 8 GB of free disk space |
| Models downloading at startup | This is expected on the first local run; Docker bakes them into the image |
| Container shows `unhealthy` | Check logs with `docker logs recall-ai-app` for errors |
| `uv` command not found | Install uv: `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
