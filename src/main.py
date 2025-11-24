#!/usr/bin/env python3
"""
FastAPI backend for RAG chatbot.

To run:
1. Create a .env file in the project root with: GROQ_API_KEY=your_api_key_here
2. Run: uvicorn src.main:app --reload
"""

import os
import pickle
import faiss
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from groq import Groq

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="HR Chatbot RAG API")

# Global variables for loaded assets
model = None
index = None
chunks = None
groq_client = None

class QueryRequest(BaseModel):
    query: str

@app.on_event("startup")
async def load_assets():
    """Load all necessary assets at startup."""
    global model, index, chunks, groq_client
    
    print("Loading Sentence Transformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Loading FAISS index...")
    index_path = Path('data/faiss_index.bin')
    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found at {index_path}")
    index = faiss.read_index(str(index_path))
    
    print("Loading text chunks...")
    chunks_path = Path('data/chunks.pkl')
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found at {chunks_path}")
    with open(chunks_path, 'rb') as f:
        chunks = pickle.load(f)
    
    print("Initializing Groq client...")
    api_key = os.getenv('GROQ_API_KEY')
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables")
    groq_client = Groq(api_key=api_key)
    print("All assets loaded successfully.")

def retrieve_context(query: str, index, model, chunks, k: int = 3) -> str:
    """Retrieve relevant context for a query."""
    query_embedding = model.encode([query])
    distances, indices = index.search(query_embedding.astype('float32'), k)
    relevant_chunks = [chunks[idx] for idx in indices[0]]
    return "\n\n".join(relevant_chunks)

def classify_query(query: str) -> str:
    """Classify the user's query as either 'HR_POLICY' or 'GENERAL'."""
    prompt = f"""
    Analyze the user's query and classify it into one of two categories:
    1. HR_POLICY: The user is asking a specific question that can likely be answered by an HR policy document (e.g., questions about leave, benefits, dress code).
    2. GENERAL: The user is making a general conversational statement, a greeting, or asking a question that is clearly not related to HR policy (e.g., 'hi', 'thank you', 'what is the weather?', 'who are you?').

    User Query: "{query}"

    Return ONLY the category name: 'HR_POLICY' or 'GENERAL'.
    """
    
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=10
    )
    classification = response.choices[0].message.content.strip()
    return classification

@app.post("/query")
async def query_endpoint(request: QueryRequest):
    """Process user query and return LLM response."""
    try:
        # Step 1: Classify the user's intent
        intent = classify_query(request.query)
        print(f"Query classified as: {intent}")

        if "HR_POLICY" in intent:
            # Step 2a: Proceed with the RAG pipeline for policy-related questions
            print("Handling policy-related query with RAG...")
            context = retrieve_context(request.query, index, model, chunks)
            
            prompt = f"""Based on the following HR policy information, please answer the user's question:

            Context:
            ---
            {context}
            ---

            Question: {request.query}

            Please provide a helpful and accurate answer based *only* on the provided context. If the context doesn't contain the answer, say that the information is not available in the policy document."""
            
            response = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1000
            )
        else: # Handles "GENERAL" and any unexpected classification
            # Step 2b: Handle general conversation directly
            print("Handling general query (bypassing RAG)...")
            prompt = f"""You are a friendly and helpful HR Policy Assistant. The user said: "{request.query}". 
            Provide a short, polite, and conversational response. If asked who you are, identify yourself as the HR Policy Assistant. Do not answer questions that are not related to HR policies."""
            
            response = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=150
            )
        
        return {"response": response.choices[0].message.content}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

