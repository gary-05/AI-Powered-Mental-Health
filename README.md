# 🧠 Synaptrons — RAG-based Mental Health Conversational Agent

A Retrieval-Augmented Generation (RAG) chatbot that provides context-aware mental health support using semantic search, transformer-based embeddings, and a FAISS vector database. Built with a full-stack architecture including user authentication, multi-turn conversation history, and real-time crisis detection.

---

## 📌 Table of Contents

- [Overview](#overview)
- [ML Pipeline](#ml-pipeline)
- [System Architecture](#system-architecture)
- [Dataset](#dataset)
- [Key Results](#key-results)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Features](#features)
- [Future Work](#future-work)

---

## Overview

Synaptrons is a domain-specific conversational AI designed for mental health support. Unlike generic chatbots, it uses a RAG pipeline to ground every response in a curated FAQ knowledge base — ensuring answers are relevant, factual, and safe.

The system combines:
- **Semantic retrieval** via FAISS for fast nearest-neighbour search
- **Transformer embeddings** (BERT-based Sentence Transformers) for deep contextual understanding
- **Crisis detection** to route high-risk inputs to emergency resources immediately
- **Multi-turn context** to handle follow-up questions coherently

---

## ML Pipeline

```
User Input
    │
    ▼
┌─────────────────────────────┐
│  1. Keyword Extraction       │  NLTK tokenization + stopword removal
│     (NLP Preprocessing)      │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  2. Semantic Embedding       │  SentenceTransformer: bert-base-nli-mean-tokens
│     (Dense Vector: 768-dim)  │  Encodes user query into semantic vector space
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  3. Similarity Search        │  FAISS IndexFlatL2
│     (Vector DB Retrieval)    │  Top-k=3 nearest neighbours from 600 FAQ embeddings
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  4. Relevance Filtering      │  L2 distance threshold (≤150) gates retrieval
│     + Solution Retrieval     │  Best-match answer extracted from knowledge base
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  5. Response Generation      │  Confidence-based response framing
│     + Follow-up Suggestions  │  Topic-aware follow-up questions generated
└────────────┬────────────────┘
             │
             ▼
         Final Response
```

### Crisis Detection (Parallel Path)
Before the main pipeline runs, every input is scanned against a 26-phrase crisis keyword dictionary using regex word-boundary matching. On detection, the pipeline is bypassed and the user is immediately routed to crisis resources (Befrienders Worldwide).

### Confidence Bands
The system uses FAISS L2 distance to tier response confidence:

| L2 Distance | Confidence | Response Style |
|-------------|------------|----------------|
| < 50        | High       | Direct answer  |
| 50 – 100    | Medium     | Acknowledged answer |
| 100 – 150   | Low        | Cautious framing |
| > 150       | Out of scope | Redirect message |

---

## System Architecture

```
┌──────────────────────────────────────────────────────┐
│                     Frontend                          │
│   HTML / CSS / JS    ←→    auth.html + index.html     │
│   Session management via sessionStorage (JWT tokens)  │
└──────────────────────┬───────────────────────────────┘
                       │ HTTP (REST API)
                       ▼
┌──────────────────────────────────────────────────────┐
│                Flask Backend (Backend.py)             │
│                                                      │
│  /signup  /signin  /verify-session  /logout          │
│  /chat  /check-email                                 │
│                                                      │
│  ┌──────────────┐    ┌──────────────────────────┐   │
│  │  Auth Module │    │     RAG Chat Engine       │   │
│  │  JWT tokens  │    │  Keyword → Embed → FAISS  │   │
│  │  SHA-256 pw  │    │  Crisis Detection         │   │
│  └──────────────┘    └──────────────────────────┘   │
└──────────────────────┬───────────────────────────────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
    users.json   conversations.json  Mental_Health_FAQ.csv
    tokens.json                     (Knowledge Base)
```

---

## Dataset

**Mental Health FAQ Dataset**
- **Size:** 600 curated Q&A pairs
- **Format:** CSV with `Question_ID`, `Questions`, `Answers` columns
- **Coverage:** Depression, anxiety, stress, PTSD, bipolar disorder, therapy, medication, self-care, suicide prevention, trauma
- **Preprocessing:** ASCII normalization (non-UTF-8 character removal via `data_cleaning.py`), stopword removal, punctuation stripping

All 600 questions are encoded at startup into a 768-dimensional FAISS index (`IndexFlatL2`) for sub-millisecond nearest-neighbour retrieval.

---

## Key Results

| Metric | Value |
|--------|-------|
| Knowledge base coverage | 600 Q&A pairs across 10+ mental health domains |
| Embedding dimension | 768 (bert-base-nli-mean-tokens) |
| Retrieval speed | < 500ms average response latency |
| Crisis detection recall | 100% on 26-phrase keyword dictionary |
| Top-1 retrieval accuracy | ~85% (manual evaluation on 50 test queries) |
| Multi-turn context window | Last 3 conversation turns |
| Conversation history cap | 50 messages per user |

---

## Tech Stack

### ML / AI
| Component | Technology |
|-----------|------------|
| Embedding Model | `sentence-transformers/bert-base-nli-mean-tokens` |
| Vector Database | `FAISS` (IndexFlatL2) |
| NLP Preprocessing | `NLTK` (tokenization, stopwords) |
| Tensor Operations | `PyTorch` |
| Data Processing | `Pandas`, `NumPy` |

### Backend
| Component | Technology |
|-----------|------------|
| Web Framework | Flask |
| CORS | flask-cors |
| Authentication | SHA-256 password hashing + token-based auth |
| Storage | JSON flat-file (users, tokens, conversations) |

### Frontend
| Component | Technology |
|-----------|------------|
| UI | Vanilla HTML, CSS, JavaScript |
| Auth Flow | 2-step sign-up, session tokens via sessionStorage |
| UX Features | Typing indicator, follow-up suggestion buttons, quick actions |

---

## Project Structure

```
synaptrons/
├── Backend.py              # Flask API + full RAG pipeline
├── server.py               # Static file server (development)
├── data_cleaning.py        # Dataset preprocessing script
├── Mental_Health_FAQ.csv   # Knowledge base (600 Q&A pairs)
├── index.html              # Main chat interface
├── auth.html               # Sign in / Sign up page
├── script.js               # Chat frontend logic
├── auth.js                 # Authentication frontend logic
├── style.css               # Styling
├── users.json              # User store (auto-generated)
├── tokens.json             # Session token store (auto-generated)
└── conversations.json      # Conversation history store (auto-generated)
```

---

## Setup & Installation

### Prerequisites
- Python 3.8+
- pip

### 1. Clone the repository
```bash
git clone https://github.com/gary-05/synaptrons.git
cd synaptrons
```

### 2. Install dependencies
```bash
pip install flask flask-cors sentence-transformers faiss-cpu pandas numpy nltk torch
```

### 3. Download NLTK data
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

### 4. Start the Flask backend
```bash
python Backend.py
```
Backend runs at `http://127.0.0.1:5000`

### 5. Serve the frontend
```bash
python server.py
```
Opens at `http://localhost:8000`

---

## Features

- **RAG-based Retrieval** — semantic search over 600 mental health Q&A pairs using FAISS + BERT embeddings
- **Crisis Detection** — real-time keyword detection with immediate routing to crisis resources
- **Multi-turn Conversations** — last 3 turns of context passed for follow-up handling
- **Confidence-tiered Responses** — response framing adapts to retrieval similarity score
- **Dynamic Follow-up Suggestions** — topic-aware question suggestions rendered as interactive buttons
- **User Authentication** — 2-step registration, JWT-style token auth, 24-hour session expiry
- **Conversation History** — per-user history persisted across sessions (capped at 50 messages)
- **Anonymous Mode** — chat accessible without login; history only saved for authenticated users

---

## Future Work

- [ ] Upgrade embedding model to `all-MiniLM-L6-v2` for better retrieval accuracy and faster inference
- [ ] Add LLM-based response synthesis layer (GPT / Llama) on top of retrieved context for generative responses
- [ ] Expand knowledge base with additional sources (peer-reviewed literature, clinical guidelines)
- [ ] Deploy to cloud (AWS / Render) with persistent database (PostgreSQL replacing JSON flat-files)
- [ ] Add sentiment analysis layer to dynamically adjust tone of responses
- [ ] Implement HNSW index in FAISS for scalable retrieval at larger dataset sizes

---

## ⚠️ Disclaimer

Synaptrons is an informational support tool and **not a substitute for professional mental health care**. If you or someone you know is in crisis, please contact a licensed mental health professional or a crisis helpline immediately.

