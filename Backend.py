from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer, util
import pandas as pd
import torch
import faiss
import numpy as np
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string
from flask_cors import CORS
import json
import os
import hashlib
import secrets
from functools import wraps
from datetime import datetime, timedelta

# Dataset Extraction and preprocessing
app = Flask(__name__)
app.secret_key = secrets.token_hex(16)
CORS(app, origins=["http://127.0.0.1:5500", "http://127.0.0.1:8000", "http://localhost:8000", "http://localhost:5500"])

# User storage file
USERS_FILE = "users.json"
TOKENS_FILE = "tokens.json"
CONVERSATIONS_FILE = "conversations.json"

# Load users from file
def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {}

# Save users to file
def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

# Load tokens from file
def load_tokens():
    if os.path.exists(TOKENS_FILE):
        with open(TOKENS_FILE, 'r') as f:
            return json.load(f)
    return {}

# Save tokens to file
def save_tokens(tokens):
    with open(TOKENS_FILE, 'w') as f:
        json.dump(tokens, f, indent=2)

# Load conversations from file
def load_conversations():
    if os.path.exists(CONVERSATIONS_FILE):
        with open(CONVERSATIONS_FILE, 'r') as f:
            return json.load(f)
    return {}

# Save conversations to file
def save_conversations(conversations):
    with open(CONVERSATIONS_FILE, 'w') as f:
        json.dump(conversations, f, indent=2)

# Get user's conversation history
def get_conversation_history(email, limit=5):
    conversations = load_conversations()
    if email in conversations:
        return conversations[email][-limit:]  # Get last N messages
    return []

# Add message to conversation history
def add_to_conversation(email, user_message, bot_response):
    conversations = load_conversations()
    if email not in conversations:
        conversations[email] = []
    
    conversations[email].append({
        "user": user_message,
        "bot": bot_response,
        "timestamp": datetime.now().isoformat()
    })
    
    # Keep only last 50 messages per user
    if len(conversations[email]) > 50:
        conversations[email] = conversations[email][-50:]
    
    save_conversations(conversations)

# Hash password
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# Generate token
def generate_token():
    return secrets.token_urlsafe(32)

# Verify token
def verify_token(token):
    tokens = load_tokens()
    if token in tokens:
        token_data = tokens[token]
        # Check if token is expired (24 hours)
        expiry = datetime.fromisoformat(token_data['expiry'])
        if datetime.now() < expiry:
            return token_data['email']
    return None

# Authentication decorator
def require_auth(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        token = None
        auth_header = request.headers.get('Authorization')
        if auth_header:
            try:
                token = auth_header.split(' ')[1]
            except:
                pass
        
        if not token:
            return jsonify({'error': 'No token provided'}), 401
        
        email = verify_token(token)
        if not email:
            return jsonify({'error': 'Invalid or expired token'}), 401
        
        return f(*args, **kwargs)
    return decorated_function 
# Route for the home page
@app.route("/", methods=["GET"])
def home():
    return "Flask app is running!"


faq_df = pd.read_csv("Mental_Health_FAQ.csv")

questions = faq_df["Questions"].tolist()
answers = faq_df["Answers"].tolist()

# Transformer Model
transformer_model = SentenceTransformer("bert-base-nli-mean-tokens")
question_embeddings = transformer_model.encode(questions, convert_to_tensor=True)

# Vector Database
dimension = question_embeddings.shape[1]
vector_db = faiss.IndexFlatL2(dimension)
vector_db.add(question_embeddings.cpu().detach().numpy())

stop_words = set(stopwords.words('english'))

def keyword_extraction_module(text):
    """Extract important keywords from user input"""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    word_tokens = word_tokenize(text)
    keywords = [word for word in word_tokens if word not in stop_words]
    return keywords, text

def semantic_understanding(text, keywords):
    """Process text through semantic understanding using transformer model"""
    return transformer_model.encode(text, convert_to_tensor=True)

def similarity_search(embedding, vector_database):
    """Search the vector database for similar questions"""
    D, I = vector_database.search(embedding.cpu().detach().numpy().reshape(1, -1), k=3)
    return [(idx, dist) for idx, dist in zip(I[0], D[0])]

def solution_retrieval(matches):
    """Retrieve the solution for the best match"""
    best_match_idx = matches[0][0]
    return questions[best_match_idx], answers[best_match_idx]

def response_generation_module(matched_question, answer, user_input="", similarity_score=0, conversation_context=None):
    """Generate appropriate response based on matched question and answer"""
    
    # Remove the robotic prefix and make it more natural
    # Clean up the answer (remove extra whitespace, newlines)
    answer = answer.strip()
    
    # Create more conversational responses based on confidence
    if similarity_score < 50:  # High confidence
        # Direct, confident response
        response = answer
    elif similarity_score < 100:  # Medium confidence
        # Acknowledge the question naturally
        response = f"I understand you're asking about this. {answer}"
    else:  # Lower confidence but still relevant
        # More cautious, still helpful
        response = f"This might be helpful: {answer}"
    
    # Generate follow-up question suggestions based on the topic
    follow_ups = generate_follow_up_questions(matched_question, answer)
    
    return response, follow_ups

def generate_follow_up_questions(matched_question, answer):
    """Generate relevant follow-up questions based on the answer"""
    follow_ups = []
    
    # Extract key topics from the matched question and answer
    question_lower = matched_question.lower()
    answer_lower = answer.lower()
    combined_text = question_lower + " " + answer_lower
    
    # Mental health topic mappings
    topic_followups = {
        "anxiety": ["How can I manage anxiety attacks?", "What are natural ways to reduce anxiety?", "When should I seek help for anxiety?"],
        "depress": ["What are the signs of depression?", "How can I support someone with depression?", "What treatments are available for depression?"],
        "stress": ["How can I reduce daily stress?", "What causes chronic stress?", "What are healthy coping mechanisms for stress?"],
        "therapy": ["How do I find a therapist?", "What types of therapy are available?", "How long does therapy take?"],
        "medication": ["What should I know about mental health medications?", "How do medications help with mental health?", "What are the side effects of mental health medications?"],
        "suicide": ["How can I help someone who is suicidal?", "What are warning signs of suicide?", "Where can I get immediate help?"],
        "self-care": ["What are effective self-care practices?", "How do I create a self-care routine?", "Why is self-care important for mental health?"],
        "mental illness": ["What causes mental illness?", "How is mental illness treated?", "Can mental illness be prevented?"],
        "bipolar": ["What is bipolar disorder?", "How is bipolar disorder treated?", "What are the symptoms of bipolar disorder?"],
        "ptsd": ["What is PTSD?", "How is PTSD treated?", "What causes PTSD?"],
        "trauma": ["How does trauma affect mental health?", "What are the effects of trauma?", "How can I recover from trauma?"]
    }
    
    # Find relevant follow-ups based on topics found
    for topic, questions in topic_followups.items():
        if topic in combined_text:
            follow_ups.extend(questions[:2])  # Get 2 relevant questions per topic
            if len(follow_ups) >= 3:  # Limit to 3 total follow-ups
                break
    
    # Remove duplicates while preserving order
    seen = set()
    unique_follow_ups = []
    for q in follow_ups:
        if q not in seen:
            seen.add(q)
            unique_follow_ups.append(q)
    
    return unique_follow_ups[:3]  # Return max 3 follow-up questions as list

crisis_keywords = [
    "kill myself", "suicidal", "end my life", "don't want to live", "hurt myself",
    "want to die", "suicide", "cut myself", "die", "overdose", "jump off", "hang myself", 
    "can't go on", "done with life", "end it all", "tired of living", "bleed", "self-harm",
    "burn myself", "no hope", "slit my wrists", "use a gun", "drink poison", 
    "i feel empty", "i'm a burden", "hate myself", "feel worthless"
]

def detect_crisis(text):
    """Detect potential crisis from user input"""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))  
    return any(re.search(r'\b' + re.escape(phrase) + r'\b', text) for phrase in crisis_keywords)

# Authentication routes
@app.route("/check-email", methods=["POST"])
def check_email():
    try:
        data = request.json
        email = data.get("email", "").lower().strip()
        
        if not email:
            return jsonify({"error": "Email is required"}), 400
        
        users = load_users()
        exists = email in users
        
        return jsonify({"exists": exists})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/signup", methods=["POST"])
def signup():
    try:
        data = request.json
        email = data.get("email", "").lower().strip()
        password = data.get("password", "")
        name = data.get("name", "").strip()
        contact = data.get("contact", "").strip()
        location = data.get("location", "").strip()
        emergency_contact = data.get("emergency_contact", "").strip()
        
        # Validation
        if not all([email, password, name, contact, location, emergency_contact]):
            return jsonify({"error": "All fields are required"}), 400
        
        if len(password) < 6:
            return jsonify({"error": "Password must be at least 6 characters"}), 400
        
        users = load_users()
        
        # Check if user already exists
        if email in users:
            return jsonify({"error": "Email already registered"}), 400
        
        # Create user
        users[email] = {
            "email": email,
            "password_hash": hash_password(password),
            "name": name,
            "contact": contact,
            "location": location,
            "emergency_contact": emergency_contact,
            "created_at": datetime.now().isoformat()
        }
        
        save_users(users)
        
        # Generate token
        token = generate_token()
        tokens = load_tokens()
        tokens[token] = {
            "email": email,
            "created_at": datetime.now().isoformat(),
            "expiry": (datetime.now() + timedelta(hours=24)).isoformat()
        }
        save_tokens(tokens)
        
        return jsonify({
            "message": "Registration successful",
            "token": token
        }), 201
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/signin", methods=["POST"])
def signin():
    try:
        data = request.json
        email = data.get("email", "").lower().strip()
        password = data.get("password", "")
        
        if not email or not password:
            return jsonify({"error": "Email and password are required"}), 400
        
        users = load_users()
        
        if email not in users:
            return jsonify({"error": "Invalid email or password"}), 401
        
        user = users[email]
        password_hash = hash_password(password)
        
        if user["password_hash"] != password_hash:
            return jsonify({"error": "Invalid email or password"}), 401
        
        # Generate token
        token = generate_token()
        tokens = load_tokens()
        tokens[token] = {
            "email": email,
            "created_at": datetime.now().isoformat(),
            "expiry": (datetime.now() + timedelta(hours=24)).isoformat()
        }
        save_tokens(tokens)
        
        return jsonify({
            "message": "Sign in successful",
            "token": token
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/verify-session", methods=["POST"])
def verify_session():
    try:
        data = request.json
        token = data.get("token", "")
        
        if not token:
            return jsonify({"valid": False}), 200
        
        email = verify_token(token)
        if email:
            return jsonify({"valid": True, "email": email}), 200
        else:
            return jsonify({"valid": False}), 200
            
    except Exception as e:
        return jsonify({"valid": False}), 200

@app.route("/logout", methods=["POST"])
def logout():
    try:
        data = request.json
        token = data.get("token", "")
        
        if token:
            tokens = load_tokens()
            if token in tokens:
                del tokens[token]
                save_tokens(tokens)
        
        return jsonify({"message": "Logged out successfully"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/chat", methods=["POST"])
def chat():
    try:
        # Get user email from token
        token = None
        auth_header = request.headers.get('Authorization')
        if auth_header:
            try:
                token = auth_header.split(' ')[1]
            except:
                pass
        
        email = verify_token(token) if token else None
        
        user_input = request.json.get("query", "")
        if not user_input:
            return jsonify({"error": "Empty query received"}), 400
        
        # Get conversation history for context
        conversation_history = get_conversation_history(email, limit=3) if email else []
        
        # Crisis detection
        if detect_crisis(user_input):
            crisis_response = (
                "I'm really sorry you're feeling this way. Please know that you're not alone — help is always available.\n\n"
                "If you are in crisis, feeling overwhelmed, or thinking about harming yourself, please reach out to a trained mental health professional immediately.\n\n"
                "🌐 24/7 Support:\n"
                "📞 Befrienders Worldwide: https://www.befrienders.org\n"
                "This organization connects people to local crisis centers in over 30 countries.\n\n"
                "Your life matters. Please don't hesitate — you're important, and support is just a step away."
            )
            if email:
                add_to_conversation(email, user_input, crisis_response)
            return jsonify({
                "question": user_input,
                "answer": crisis_response,
                "matched_question": None,
                "similarity_score": None,
                "relevance": True,
                "crisis_detected": True
            })
        
        # Enhance user input with conversation context if available
        contextual_input = user_input
        if conversation_history:
            # Add recent context to help with follow-up questions
            recent_topics = [msg["user"][:50] for msg in conversation_history[-2:]]
            if recent_topics:
                contextual_input = f"Context: {' '.join(recent_topics)}. Current question: {user_input}"
        
        keywords, processed_text = keyword_extraction_module(user_input)
        user_embedding = semantic_understanding(user_input, keywords)
        matches = similarity_search(user_embedding, vector_db)
        top_score = float(matches[0][1])
        similarity_threshold = 150  # Lower = more similar
        
        # Improved relevance check with better messaging
        if top_score > similarity_threshold:
            helpful_response = (
                "I'm here to help with mental health questions. Could you rephrase your question or ask about:\n"
                "• Anxiety and stress management\n"
                "• Depression and mood\n"
                "• Therapy and treatment options\n"
                "• Self-care and coping strategies\n"
                "• Mental health conditions\n\n"
                "Feel free to ask me anything related to mental health and wellness."
            )
            if email:
                add_to_conversation(email, user_input, helpful_response)
            return jsonify({
                "question": user_input,
                "answer": helpful_response,
                "matched_question": None,
                "similarity_score": top_score,
                "relevance": False
            })

        matched_question, answer = solution_retrieval(matches)
        
        # Generate more conversational response with context
        response, follow_ups = response_generation_module(
            matched_question, 
            answer, 
            user_input=user_input,
            similarity_score=top_score,
            conversation_context=conversation_history
        )
        
        # Save to conversation history
        if email:
            add_to_conversation(email, user_input, response)

        return jsonify({
            "question": user_input,
            "answer": response,
            "matched_question": matched_question,
            "similarity_score": top_score,
            "relevance": True,
            "follow_ups": follow_ups if follow_ups else []
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)