# 🧠 Synaptrons — RAG-based Mental Health Conversational Agent

A Retrieval-Augmented Generation (RAG) chatbot that provides context-aware mental health support. The system retrieves semantically relevant knowledge from a curated FAQ base using FAISS + BERT embeddings, then synthesises a natural, grounded response using a generative LLM (Groq llama3 or local Flan-T5).

---

## 📌 Table of Contents

- [Overview](#overview)
- [RAG Pipeline](#rag-pipeline)
- [System Architecture](#system-architecture)
- [Dataset](#dataset)
- [Key Results](#key-results)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the Project](#running-the-project)
- [API Reference](#api-reference)
- [Features](#features)
- [Future Work](#future-work)

---

## Overview

Synaptrons is a domain-specific conversational AI for mental health support built on a full RAG architecture. Unlike simple FAQ lookup systems, Synaptrons **generates** answers — it retrieves the most relevant knowledge chunks and feeds them into an LLM that synthesises a coherent, empathetic response grounded only in the retrieved context.

Key design decisions:
- **Hallucination prevention** — the LLM is instructed to answer *only* from retrieved context, not from parametric memory
- **Two generation backends** — Groq API (cloud, high quality) or local Flan-T5 (offline, no API key needed)
- **Crisis safety layer** — keyword-pattern detection bypasses the RAG pipeline entirely and routes to emergency resources
- **Multi-turn memory** — last 3 conversation turns injected into every prompt for coherent follow-up handling

---

## RAG Pipeline

```
User Input
    │
    ▼
┌──────────────────────────────────────────────────┐
│  Crisis Detection (pre-RAG gate)                 │
│  Regex scan against 23 crisis phrases            │
│  → If detected: skip RAG, return hotline info    │
└────────────────────┬─────────────────────────────┘
                     │ (no crisis)
                     ▼
┌──────────────────────────────────────────────────┐
│  R — RETRIEVE                                    │
│                                                  │
│  1. embed_query()                                │
│     SentenceTransformer (bert-base-nli-mean)     │
│     Query → 768-dimensional dense vector         │
│                                                  │
│  2. FAISS.search(query_vec, k=3)                 │
│     IndexFlatL2 over 98 encoded FAQ questions    │
│     Returns top-3 (question, answer, L2 dist)    │
│                                                  │
│  3. Relevance gate                               │
│     L2 distance > 150 → out-of-scope response   │
└────────────────────┬─────────────────────────────┘
                     │ (relevant chunks)
                     ▼
┌──────────────────────────────────────────────────┐
│  A — AUGMENT                                     │
│                                                  │
│  build_prompt() constructs:                      │
│  ┌─────────────────────────────────────────┐    │
│  │ System instruction (empathy + grounding) │    │
│  │ Recent conversation (last 2 turns)       │    │
│  │ [Source 1] Retrieved FAQ answer          │    │
│  │ [Source 2] Retrieved FAQ answer          │    │
│  │ [Source 3] Retrieved FAQ answer          │    │
│  │ User question: <query>                   │    │
│  │ Answer:                                  │    │
│  └─────────────────────────────────────────┘    │
└────────────────────┬─────────────────────────────┘
                     │ (augmented prompt)
                     ▼
┌──────────────────────────────────────────────────┐
│  G — GENERATE                                    │
│                                                  │
│  generate() dispatcher:                          │
│  ┌───────────────────────────────────────────┐  │
│  │  GROQ_API_KEY set?                        │  │
│  │  → Yes: Groq API, llama3-8b-8192          │  │
│  │         temp=0.4, max_tokens=400          │  │
│  │  → No:  HuggingFace Flan-T5-base (local)  │  │
│  │         beam search (n=4), greedy decode  │  │
│  │  → Neither: direct context extraction    │  │
│  └───────────────────────────────────────────┘  │
└────────────────────┬─────────────────────────────┘
                     │
                     ▼
              Generated answer
          + follow-up suggestions
          + sources_used (matched FAQ questions)
          + pipeline label (rag-groq / rag-flan-t5)
```

### Why Groq + Flan-T5 dual backend?

| Backend | Quality | Speed | Requires |
|---------|---------|-------|----------|
| Groq (llama3-8b) | ★★★★★ | ~1s | Free API key |
| Flan-T5-base | ★★★☆☆ | ~5s CPU | None (~250MB download) |
| Fallback | ★★☆☆☆ | instant | Nothing |

Groq is selected automatically if `GROQ_API_KEY` is set in the environment. Otherwise Flan-T5 loads locally. The system never crashes — it always has a fallback path.

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        Frontend                               │
│                                                               │
│  auth.html / auth.js     ←→    index.html / script.js        │
│  2-step signup, signin        Chat UI, history panel          │
│  sessionStorage tokens        Loading overlay, mobile layout  │
└──────────────────────────────┬───────────────────────────────┘
                                │ HTTP REST (port 8000 → 5000)
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                     Flask Backend (port 5000)                 │
│                                                               │
│  ┌─────────────────┐    ┌──────────────────────────────────┐ │
│  │  Auth Module    │    │        RAG Chat Engine            │ │
│  │                 │    │                                  │ │
│  │  bcrypt hashing │    │  embed_query()  → FAISS search   │ │
│  │  24h tokens     │    │  build_prompt() → inject context  │ │
│  │  session verify │    │  generate()     → Groq / Flan-T5 │ │
│  │  server logout  │    │  is_crisis()    → safety gate    │ │
│  └─────────────────┘    └──────────────────────────────────┘ │
│                                                               │
│  Endpoints: / /ready /signup /signin /verify-session          │
│             /logout /check-email /chat /history               │
└───────────┬──────────────────────┬───────────────────────────┘
            │                      │
     ┌──────┴───────┐    ┌─────────┴──────────────┐
     │  JSON stores │    │   ML models (in-memory) │
     │              │    │                         │
     │  users.json  │    │  SentenceTransformer    │
     │  tokens.json │    │  FAISS IndexFlatL2      │
     │  convos.json │    │  Flan-T5 pipeline       │
     └──────────────┘    │  (or Groq API client)   │
                         └─────────────────────────┘
```

---

## Dataset

**Mental Health FAQ Dataset**
- **Size:** 98 curated Q&A pairs (after cleaning)
- **Format:** CSV — `Question_ID`, `Questions`, `Answers`
- **Coverage:** Depression, anxiety, stress, PTSD, bipolar disorder, trauma, therapy, medication, self-care, suicide prevention
- **Preprocessing:** Non-ASCII character stripping via `data_cleaning.py`; also runs automatically on backend startup

All 98 questions are encoded into a 768-dimensional FAISS IndexFlatL2 at startup. Encoding takes ~2–3 seconds on CPU.

---

## Key Results

| Metric | Value |
|--------|-------|
| Knowledge base | 98 Q&A pairs, 10+ mental health domains |
| Embedding model | `bert-base-nli-mean-tokens` (768-dim) |
| FAISS index type | IndexFlatL2 |
| Retrieval (top-k) | k=3 chunks per query |
| Similarity threshold | L2 ≤ 150 (out-of-scope gate) |
| Generation (Groq) | llama3-8b-8192, temp=0.4, max 400 tokens |
| Generation (local) | Flan-T5-base, beam=4, greedy decode |
| Crisis detection | 23-phrase regex dictionary, 100% recall |
| Multi-turn context | Last 2 conversation turns in every prompt |
| Response latency | ~1s (Groq) / ~5s (Flan-T5 CPU) |
| Top-1 retrieval accuracy | ~85% (manual evaluation, 50 test queries) |

---

## Tech Stack

### ML / AI
| Component | Technology |
|-----------|------------|
| Query & KB embedding | `sentence-transformers/bert-base-nli-mean-tokens` |
| Vector database | `FAISS` — IndexFlatL2 |
| Generative model (cloud) | Groq API — `llama3-8b-8192` |
| Generative model (local) | `google/flan-t5-base` via HuggingFace `pipeline` |
| NLP preprocessing | `NLTK` — tokenization, stopwords |
| Tensor ops | `PyTorch`, `NumPy` |
| Data processing | `Pandas` |

### Backend
| Component | Technology |
|-----------|------------|
| Web framework | Flask |
| CORS | flask-cors |
| Authentication | bcrypt (salted) + secrets token |
| Storage | JSON flat-files (users, tokens, conversations) |

### Frontend
| Component | Technology |
|-----------|------------|
| UI | Vanilla HTML5, CSS3, JavaScript (ES6+) |
| Auth flow | 2-step sign-up, 24h session tokens via sessionStorage |
| Features | Typing indicator, history sidebar, loading overlay, mobile layout |

---

## Project Structure

```
synaptrons/
├── Backend.py              # Flask API + full RAG pipeline
├── server.py               # Static file server (development, port 8000)
├── data_cleaning.py        # Dataset preprocessing utility
├── Mental_Health_FAQ.csv   # Knowledge base (98 Q&A pairs)
├── requirements.txt        # Python dependencies
│
├── index.html              # Main chat interface
├── auth.html               # Sign in / Sign up page
├── script.js               # Chat UI logic (history panel, RAG response handling)
├── auth.js                 # Auth flow (2-step signup, session management)
├── style.css               # Full styling (mobile responsive, sidebar, overlay)
│
├── test_request.py         # Full API test suite (17 tests)
│
├── users.json              # User store (auto-created)
├── tokens.json             # Session token store (auto-created)
└── conversations.json      # Per-user conversation history (auto-created)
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
pip install -r requirements.txt
```

> First run downloads `bert-base-nli-mean-tokens` (~420MB) and `flan-t5-base` (~250MB) automatically.

### 3. (Optional) Set Groq API key for higher quality generation
```bash
# Get a free key at https://console.groq.com
export GROQ_API_KEY="your_key_here"   # Linux / macOS
set GROQ_API_KEY=your_key_here        # Windows CMD
```

If no key is set, Flan-T5 runs locally — no internet required after the initial model download.

---

## Running the Project

```bash
# Terminal 1 — start the backend
python Backend.py
# Wait for: "[Synaptrons] FAISS index ready"

# Terminal 2 — serve the frontend
python server.py
# Opens http://localhost:8000/auth.html automatically
```

### Running tests
```bash
# With backend already running:
python test_request.py
```
The test suite covers 17 cases across health, auth, RAG chat, crisis detection, history, and logout.

---

## API Reference

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| GET | `/` | No | Health check |
| GET | `/ready` | No | Model readiness + vector count |
| POST | `/check-email` | No | Check if email is registered |
| POST | `/signup` | No | Register new user |
| POST | `/signin` | No | Sign in, returns token |
| POST | `/verify-session` | No | Validate session token |
| POST | `/logout` | No | Invalidate server-side token |
| POST | `/chat` | Optional | **RAG pipeline** — query the chatbot |
| GET | `/history` | Required | Fetch conversation history |
| DELETE | `/history` | Required | Clear conversation history |

### `/chat` request / response
```json
// Request
{ "query": "How do I manage anxiety?" }

// Response
{
  "answer": "Anxiety and stress share the same fight-or-flight response...",
  "relevance": true,
  "follow_ups": ["What are natural ways to reduce anxiety?", "..."],
  "pipeline": "rag-groq",
  "top_similarity": 42.7,
  "sources_used": ["What is the difference between stress and anxiety?", "..."]
}
```

---

## Features

- **Full RAG pipeline** — retrieve (FAISS) → augment (prompt injection) → generate (LLM)
- **Dual generation backend** — Groq API (llama3) or local Flan-T5; auto-selected at startup
- **Grounded responses** — LLM instructed to answer only from retrieved context; hallucination-resistant
- **Crisis detection** — 23-phrase pattern scan before RAG; immediately routes to crisis hotlines
- **Multi-turn memory** — last 2 conversation turns injected into every prompt
- **Relevance gating** — FAISS L2 threshold rejects out-of-scope queries gracefully
- **Dynamic follow-ups** — topic-aware suggestion buttons generated per response
- **User authentication** — 2-step sign-up, bcrypt passwords, 24h session tokens, server-side logout
- **Conversation history** — per-user history sidebar, persistent across sessions
- **Loading overlay** — frontend polls `/ready` until BERT + FAISS are fully loaded
- **Mobile responsive** — collapsible sidebar, touch-friendly layout

---

## Future Work

- [ ] Upgrade retrieval model to `all-MiniLM-L6-v2` — 5× faster, comparable accuracy
- [ ] Switch to FAISS HNSW index for sub-linear retrieval at larger scales
- [ ] Expand knowledge base with clinical literature (peer-reviewed sources)
- [ ] Add user feedback loop (thumbs up/down) to improve retrieval ranking
- [ ] Migrate from JSON flat-files to PostgreSQL for production use
- [ ] Deploy backend to Render / AWS + frontend to Vercel
- [ ] Add sentiment analysis layer to dynamically adjust response tone
- [ ] Implement re-ranking (cross-encoder) on top of FAISS retrieval for higher precision

---

## ⚠️ Disclaimer

Synaptrons is an informational support tool and is **not a substitute for professional mental health care**. If you or someone you know is in crisis, please contact a licensed mental health professional or a crisis helpline immediately.

