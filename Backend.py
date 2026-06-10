"""
Synaptrons - RAG-based Mental Health Conversational Agent
Backend: Flask REST API + Full RAG Pipeline

RAG Architecture:
  R (Retrieve)  — SentenceTransformer embeds query → FAISS top-k search
                  returns the k most semantically similar FAQ chunks
  A (Augment)   — Retrieved chunks + conversation history injected into
                  a structured prompt template
  G (Generate)  — LLM generates a natural, grounded answer from the prompt

Generation backends (auto-selected by priority):
  1. Groq API   — if GROQ_API_KEY env var is set (free tier, high quality)
  2. Flan-T5    — local HuggingFace model, CPU-safe, no API key needed
"""

# ── Imports ──────────────────────────────────────────────────────────────────
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import pandas as pd
import torch
import faiss
import numpy as np
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string
from flask_cors import CORS
import json
import os
import hashlib
import hmac
import secrets
import bcrypt
from functools import wraps
from datetime import datetime, timedelta
import threading

# ── NLTK data ─────────────────────────────────────────────────────────────────
for _resource, _kind in [("punkt", "tokenizers"), ("punkt_tab", "tokenizers"), ("stopwords", "corpora")]:
    try:
        nltk.data.find(f"{_kind}/{_resource}")
    except LookupError:
        nltk.download(_resource, quiet=True)

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = secrets.token_hex(16)
CORS(app, origins=[
    "http://127.0.0.1:5500", "http://127.0.0.1:8000",
    "http://localhost:8000",  "http://localhost:5500",
])

# ── File paths ────────────────────────────────────────────────────────────────
BASE_DIR           = os.path.dirname(os.path.abspath(__file__))
USERS_FILE         = os.path.join(BASE_DIR, "users.json")
TOKENS_FILE        = os.path.join(BASE_DIR, "tokens.json")
CONVERSATIONS_FILE = os.path.join(BASE_DIR, "conversations.json")
FAQ_FILE           = os.path.join(BASE_DIR, "Mental_Health_FAQ.csv")

_file_lock = threading.Lock()

# ── JSON helpers ──────────────────────────────────────────────────────────────
def _load_json(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            try:    return json.load(f)
            except: return {}
    return {}

def _save_json(path, data):
    with _file_lock:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

load_users         = lambda: _load_json(USERS_FILE)
save_users         = lambda d: _save_json(USERS_FILE, d)
load_tokens        = lambda: _load_json(TOKENS_FILE)
save_tokens        = lambda d: _save_json(TOKENS_FILE, d)
load_conversations = lambda: _load_json(CONVERSATIONS_FILE)
save_conversations = lambda d: _save_json(CONVERSATIONS_FILE, d)

# ── Password helpers (bcrypt, with SHA-256 legacy fallback) ───────────────────
def hash_password(pw):
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode("utf-8")

def check_password(pw, hashed):
    if not (hashed.startswith("$2b$") or hashed.startswith("$2a$")):
        return hmac.compare_digest(hashlib.sha256(pw.encode()).hexdigest(), hashed)
    return bcrypt.checkpw(pw.encode(), hashed.encode())

# ── Token helpers ─────────────────────────────────────────────────────────────
def verify_token(token):
    if not token: return None
    tokens = load_tokens()
    if token not in tokens: return None
    try:
        expiry = datetime.fromisoformat(tokens[token]["expiry"])
    except (KeyError, ValueError):
        return None
    if datetime.now() >= expiry:
        del tokens[token]; save_tokens(tokens); return None
    return tokens[token].get("email")

def create_session_token(email):
    token = secrets.token_urlsafe(32)
    tokens = load_tokens()
    tokens[token] = {
        "email": email,
        "created_at": datetime.now().isoformat(),
        "expiry": (datetime.now() + timedelta(hours=24)).isoformat(),
    }
    save_tokens(tokens)
    return token

# ── Auth decorators ───────────────────────────────────────────────────────────
def require_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        auth = request.headers.get("Authorization", "")
        token = auth[7:] if auth.startswith("Bearer ") else None
        email = verify_token(token)
        if not email:
            return jsonify({"error": "Unauthorized — please sign in"}), 401
        request.user_email = email
        return f(*args, **kwargs)
    return decorated

def optional_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        auth = request.headers.get("Authorization", "")
        token = auth[7:] if auth.startswith("Bearer ") else None
        request.user_email = verify_token(token)
        return f(*args, **kwargs)
    return decorated

# ── Conversation helpers ──────────────────────────────────────────────────────
def get_recent_turns(email, n=3):
    """Return last n (user, bot) turn pairs for a user."""
    if not email: return []
    history = load_conversations().get(email, [])
    return history[-n:]

def add_to_conversation(email, user_msg, bot_msg):
    if not email: return
    convs = load_conversations()
    if email not in convs: convs[email] = []
    convs[email].append({
        "user": user_msg,
        "bot":  bot_msg,
        "timestamp": datetime.now().isoformat(),
    })
    if len(convs[email]) > 100:
        convs[email] = convs[email][-100:]
    save_conversations(convs)

# ═════════════════════════════════════════════════════════════════════════════
# RAG PIPELINE — loaded once at startup
# ═════════════════════════════════════════════════════════════════════════════

# ── Step 0: Load & clean dataset ──────────────────────────────────────────────
def _clean(text):
    if pd.isnull(text): return ""
    return re.sub(r"[^\x00-\x7F]+", " ", str(text)).strip()

print("[Synaptrons] Loading knowledge base...")
_df = pd.read_csv(FAQ_FILE)
_df["Questions"] = _df["Questions"].apply(_clean)
_df["Answers"]   = _df["Answers"].apply(_clean)
_df = _df[(_df["Questions"] != "") & (_df["Answers"] != "")].reset_index(drop=True)

FAQ_QUESTIONS = _df["Questions"].tolist()
FAQ_ANSWERS   = _df["Answers"].tolist()
print(f"[Synaptrons] Loaded {len(FAQ_QUESTIONS)} Q&A pairs.")

# ── Step 1 (R): Embed knowledge base → FAISS index ───────────────────────────
print("[Synaptrons] Loading retrieval model (SentenceTransformer)...")
_retriever = SentenceTransformer("bert-base-nli-mean-tokens")

print("[Synaptrons] Encoding knowledge base into FAISS index...")
_kb_embeddings = _retriever.encode(
    FAQ_QUESTIONS, convert_to_numpy=True, show_progress_bar=False
).astype(np.float32)

EMBED_DIM  = _kb_embeddings.shape[1]   # 768
FAISS_INDEX = faiss.IndexFlatL2(EMBED_DIM)
FAISS_INDEX.add(_kb_embeddings)
print(f"[Synaptrons] FAISS index ready — {FAISS_INDEX.ntotal} vectors.")

STOP_WORDS         = set(stopwords.words("english"))
SIMILARITY_THRESHOLD = 150   # L2 cutoff; beyond this = out of scope

# ── Step 2 (G): Load generative model ────────────────────────────────────────
# Priority: Groq API → local Flan-T5
# Both share the same generate_answer(prompt) interface.

GENERATOR_BACKEND = None   # "groq" | "flan-t5"
_groq_client      = None
_flan_pipeline    = None

def _init_groq():
    global _groq_client, GENERATOR_BACKEND
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return False
    try:
        from groq import Groq
        _groq_client = Groq(api_key=api_key)
        # Quick smoke test
        _groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=5,
        )
        GENERATOR_BACKEND = "groq"
        print("[Synaptrons] Generator: Groq API (llama3-8b-8192) ✓")
        return True
    except Exception as e:
        print(f"[Synaptrons] Groq init failed ({e}), falling back to Flan-T5.")
        return False

def _init_flan():
    global _flan_pipeline, GENERATOR_BACKEND
    try:
        from transformers import pipeline as hf_pipeline
        print("[Synaptrons] Loading generator: google/flan-t5-base (local)...")
        _flan_pipeline = hf_pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            device=-1,          # CPU
            max_new_tokens=300,
        )
        GENERATOR_BACKEND = "flan-t5"
        print("[Synaptrons] Generator: Flan-T5 base (local CPU) ✓")
        return True
    except Exception as e:
        print(f"[Synaptrons] Flan-T5 init failed: {e}")
        return False

print("[Synaptrons] Initialising generation backend...")
if not _init_groq():
    _init_flan()

if GENERATOR_BACKEND is None:
    print("[Synaptrons] WARNING: No generative model loaded. "
          "Responses will fall back to retrieved text directly.")

# ═════════════════════════════════════════════════════════════════════════════
# RAG CORE FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def embed_query(text: str) -> np.ndarray:
    """Embed a single query string → float32 array (EMBED_DIM,)."""
    return _retriever.encode(text, convert_to_numpy=True).astype(np.float32)

def retrieve(query_embedding: np.ndarray, k: int = 3):
    """
    R — Retrieve top-k FAQ chunks from FAISS.
    Returns list of (question, answer, l2_distance) sorted by distance.
    """
    distances, indices = FAISS_INDEX.search(query_embedding.reshape(1, -1), k)
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        if idx < len(FAQ_QUESTIONS):
            results.append((FAQ_QUESTIONS[idx], FAQ_ANSWERS[idx], float(dist)))
    return results

def build_prompt(user_query: str, retrieved_chunks: list, history: list) -> str:
    """
    A — Augment: build the prompt that injects retrieved context +
    conversation history into the generation request.
    """
    # Format retrieved context — top-3 answers concatenated
    context_parts = []
    for i, (q, a, _) in enumerate(retrieved_chunks, 1):
        # Truncate very long answers to keep prompt manageable
        a_trimmed = a[:600] + "..." if len(a) > 600 else a
        context_parts.append(f"[Source {i}] {a_trimmed}")
    context_block = "\n\n".join(context_parts)

    # Format conversation history (last 2 turns for context continuity)
    history_block = ""
    if history:
        lines = []
        for turn in history[-2:]:
            lines.append(f"User: {turn['user']}")
            lines.append(f"Assistant: {turn['bot'][:200]}...")
        history_block = "\n".join(lines)

    # Prompt template — instruction-style for Flan-T5 and Groq
    prompt = (
        "You are Synaptrons, a compassionate and knowledgeable mental health support assistant. "
        "Your role is to provide accurate, empathetic, and helpful information about mental health. "
        "Use ONLY the context provided below to answer the question. "
        "If the context does not contain enough information, say so honestly. "
        "Keep your response clear, warm, and supportive.\n\n"
    )

    if history_block:
        prompt += f"Recent conversation:\n{history_block}\n\n"

    prompt += (
        f"Context from knowledge base:\n{context_block}\n\n"
        f"User question: {user_query}\n\n"
        "Answer:"
    )
    return prompt

def generate(prompt: str) -> str:
    """
    G — Generate an answer using the active backend.
    Falls back to returning retrieved context directly if no model loaded.
    """
    if GENERATOR_BACKEND == "groq":
        return _generate_groq(prompt)
    elif GENERATOR_BACKEND == "flan-t5":
        return _generate_flan(prompt)
    else:
        # No generative model — extract answer portion after "Context from knowledge base:"
        # as a graceful fallback (still better than crashing)
        lines = prompt.split("Context from knowledge base:")
        if len(lines) > 1:
            context = lines[1].split("User question:")[0].strip()
            # Return first source's content
            first = context.split("[Source 2]")[0].replace("[Source 1]", "").strip()
            return first[:800] if first else "I'm sorry, I couldn't generate a response. Please try again."
        return "I'm sorry, I couldn't generate a response. Please try again."

def _generate_groq(prompt: str) -> str:
    try:
        response = _groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Synaptrons, a compassionate mental health support assistant. "
                        "Always answer using ONLY the provided context. Be empathetic and clear. "
                        "Keep responses concise (2-4 paragraphs). Never give medical diagnoses."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=400,
            temperature=0.4,   # Low temp = more factual, less hallucination
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Synaptrons] Groq generation error: {e}")
        return _fallback_from_prompt(prompt)

def _generate_flan(prompt: str) -> str:
    try:
        outputs = _flan_pipeline(
            prompt,
            max_new_tokens=300,
            do_sample=False,       # Greedy decoding = deterministic, no hallucination drift
            num_beams=4,           # Beam search for better coherence
            early_stopping=True,
        )
        result = outputs[0]["generated_text"].strip()
        # Flan-T5 sometimes echoes the prompt; strip if so
        if result.lower().startswith("you are synaptrons"):
            result = result.split("Answer:")[-1].strip()
        return result if result else _fallback_from_prompt(prompt)
    except Exception as e:
        print(f"[Synaptrons] Flan-T5 generation error: {e}")
        return _fallback_from_prompt(prompt)

def _fallback_from_prompt(prompt: str) -> str:
    """Extract first retrieved answer from prompt as last-resort fallback."""
    try:
        block = prompt.split("[Source 1]")[1].split("[Source 2]")[0].strip()
        return block[:600] if block else "I'm having trouble generating a response. Please try again."
    except Exception:
        return "I'm having trouble generating a response. Please try again."

# ── Follow-up question generation ────────────────────────────────────────────
_TOPIC_FOLLOWUPS = {
    "anxiety":        ["How can I manage anxiety attacks?",
                       "What are natural ways to reduce anxiety?",
                       "When should I seek help for anxiety?"],
    "depress":        ["What are the signs of depression?",
                       "How can I support someone with depression?",
                       "What treatments are available for depression?"],
    "stress":         ["How can I reduce daily stress?",
                       "What are healthy coping mechanisms for stress?",
                       "What causes chronic stress?"],
    "therapy":        ["How do I find a therapist?",
                       "What types of therapy are available?",
                       "How long does therapy usually take?"],
    "medication":     ["What should I know about mental health medications?",
                       "What are common side effects of mental health medications?"],
    "sleep":          ["How does sleep affect mental health?",
                       "What can I do to sleep better?"],
    "trauma":         ["How does trauma affect mental health?",
                       "How can I recover from trauma?"],
    "bipolar":        ["What are the symptoms of bipolar disorder?",
                       "How is bipolar disorder treated?"],
    "ptsd":           ["What is PTSD?", "How is PTSD treated?"],
    "self":           ["What are effective self-care practices?",
                       "How do I build a self-care routine?"],
    "mental illness": ["What causes mental illness?",
                       "How is mental illness treated?"],
}

def get_follow_ups(query: str, chunks: list) -> list:
    combined = (query + " ".join(q + a for q, a, _ in chunks)).lower()
    seen, result = set(), []
    for topic, suggestions in _TOPIC_FOLLOWUPS.items():
        if topic in combined:
            for s in suggestions[:2]:
                if s not in seen:
                    seen.add(s); result.append(s)
            if len(result) >= 3: break
    return result[:3]

# ── Crisis detection ──────────────────────────────────────────────────────────
_CRISIS_PHRASES = [
    "kill myself", "suicidal", "end my life", "don't want to live",
    "hurt myself", "want to die", "suicide", "cut myself",
    "overdose", "jump off", "hang myself", "can't go on", "done with life",
    "end it all", "tired of living", "self-harm", "burn myself",
    "no hope", "slit my wrists", "use a gun", "drink poison",
    "i'm a burden", "hate myself", "feel worthless",
]
_CRISIS_RE = [re.compile(r"\b" + re.escape(p) + r"\b") for p in _CRISIS_PHRASES]

def is_crisis(text: str) -> bool:
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return any(p.search(cleaned) for p in _CRISIS_RE)

CRISIS_RESPONSE = (
    "I'm really sorry you're feeling this way. Please know that you are not alone — "
    "help is always available, and your life matters.\n\n"
    "If you are in crisis or thinking about harming yourself, please reach out to a "
    "trained professional immediately:\n\n"
    "📞 iCall (India): 9152987821\n"
    "📞 Vandrevala Foundation (24/7, India): 1860-2662-345\n"
    "🌐 Befrienders Worldwide: https://www.befrienders.org\n\n"
    "You don't have to go through this alone. Please reach out — support is just a step away."
)

# ═════════════════════════════════════════════════════════════════════════════
# ROUTES — Auth
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "ok", "message": "Synaptrons is running",
                    "generator": GENERATOR_BACKEND or "none"})

@app.route("/ready", methods=["GET"])
def ready():
    return jsonify({
        "ready":     True,
        "vectors":   FAISS_INDEX.ntotal,
        "generator": GENERATOR_BACKEND or "none",
    })

@app.route("/check-email", methods=["POST"])
def check_email():
    data  = request.get_json(silent=True) or {}
    email = data.get("email", "").lower().strip()
    if not email:
        return jsonify({"error": "Email is required"}), 400
    return jsonify({"exists": email in load_users()})

@app.route("/signup", methods=["POST"])
def signup():
    data     = request.get_json(silent=True) or {}
    email    = data.get("email",            "").lower().strip()
    password = data.get("password",         "")
    name     = data.get("name",             "").strip()
    contact  = data.get("contact",          "").strip()
    location = data.get("location",         "").strip()
    emergency= data.get("emergency_contact","").strip()

    if not all([email, password, name, contact, location, emergency]):
        return jsonify({"error": "All fields are required"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400

    users = load_users()
    if email in users:
        return jsonify({"error": "Email already registered"}), 400

    users[email] = {
        "email": email, "password_hash": hash_password(password),
        "name": name, "contact": contact,
        "location": location, "emergency_contact": emergency,
        "created_at": datetime.now().isoformat(),
    }
    save_users(users)
    token = create_session_token(email)
    return jsonify({"message": "Registration successful", "token": token, "name": name}), 201

@app.route("/signin", methods=["POST"])
def signin():
    data     = request.get_json(silent=True) or {}
    email    = data.get("email",    "").lower().strip()
    password = data.get("password", "")
    if not email or not password:
        return jsonify({"error": "Email and password are required"}), 400
    users = load_users()
    if email not in users or not check_password(password, users[email]["password_hash"]):
        return jsonify({"error": "Invalid email or password"}), 401
    token = create_session_token(email)
    return jsonify({"message": "Sign in successful", "token": token,
                    "name": users[email].get("name", "")})

@app.route("/verify-session", methods=["POST"])
def verify_session():
    data  = request.get_json(silent=True) or {}
    email = verify_token(data.get("token", ""))
    if email:
        name = load_users().get(email, {}).get("name", "")
        return jsonify({"valid": True, "email": email, "name": name})
    return jsonify({"valid": False})

@app.route("/logout", methods=["POST"])
def logout():
    data  = request.get_json(silent=True) or {}
    token = data.get("token", "")
    if token:
        tokens = load_tokens()
        if token in tokens:
            del tokens[token]; save_tokens(tokens)
    return jsonify({"message": "Logged out successfully"})

# ═════════════════════════════════════════════════════════════════════════════
# ROUTE — Chat  (full RAG pipeline)
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/chat", methods=["POST"])
@optional_auth
def chat():
    data       = request.get_json(silent=True) or {}
    user_input = data.get("query", "").strip()
    if not user_input:
        return jsonify({"error": "Empty query received"}), 400

    email = getattr(request, "user_email", None)

    # ── Crisis gate (bypass RAG entirely) ────────────────────────────────────
    if is_crisis(user_input):
        if email:
            add_to_conversation(email, user_input, CRISIS_RESPONSE)
        return jsonify({
            "answer": CRISIS_RESPONSE,
            "crisis_detected": True,
            "follow_ups": [],
            "pipeline": "crisis-detection",
        })

    # ── R: Retrieve ───────────────────────────────────────────────────────────
    query_embedding = embed_query(user_input)
    chunks          = retrieve(query_embedding, k=3)       # [(q, a, dist), ...]
    top_distance    = chunks[0][2] if chunks else float("inf")

    # Out-of-scope gate
    if top_distance > SIMILARITY_THRESHOLD:
        oos = (
            "I'm here to help with mental health topics. Could you rephrase your question, "
            "or ask about one of these areas?\n\n"
            "• Anxiety and stress\n• Depression and mood\n"
            "• Therapy and treatment\n• Self-care and coping\n• Mental health conditions"
        )
        if email:
            add_to_conversation(email, user_input, oos)
        return jsonify({"answer": oos, "relevance": False,
                        "follow_ups": [], "pipeline": "out-of-scope"})

    # ── A: Augment ────────────────────────────────────────────────────────────
    history = get_recent_turns(email, n=3)
    prompt  = build_prompt(user_input, chunks, history)

    # ── G: Generate ───────────────────────────────────────────────────────────
    answer     = generate(prompt)
    follow_ups = get_follow_ups(user_input, chunks)

    # Persist
    if email:
        add_to_conversation(email, user_input, answer)

    return jsonify({
        "answer":           answer,
        "relevance":        True,
        "follow_ups":       follow_ups,
        "pipeline":         f"rag-{GENERATOR_BACKEND or 'fallback'}",
        "top_similarity":   round(top_distance, 2),
        "sources_used":     [q for q, _, _ in chunks],
    })

# ═════════════════════════════════════════════════════════════════════════════
# ROUTES — History
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/history", methods=["GET"])
@require_auth
def get_history():
    limit  = min(int(request.args.get("limit", 20)), 100)
    email  = request.user_email
    convs  = load_conversations()
    history = convs.get(email, [])[-limit:]
    return jsonify({"history": history, "total": len(convs.get(email, []))})

@app.route("/history", methods=["DELETE"])
@require_auth
def clear_history():
    email = request.user_email
    convs = load_conversations()
    convs[email] = []
    save_conversations(convs)
    return jsonify({"message": "Conversation history cleared"})

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
