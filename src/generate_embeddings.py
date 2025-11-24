#!/usr/bin/env python3
"""
Generate embeddings for text chunks from a cleaned text file.

Usage:
    python src/generate_embeddings.py data/hr_policy_clean.txt
"""

import sys
import pickle
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def chunk_text(text, chunk_size=1000, overlap=150):
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Don't add empty chunks
        if chunk.strip():
            chunks.append(chunk.strip())
        
        # Move start position with overlap
        start = end - overlap
        
        # Break if we've reached the end
        if end >= len(text):
            break
    
    return chunks


def main():
    if len(sys.argv) != 2:
        print("Usage: python src/generate_embeddings.py <path_to_cleaned_text_file>")
        sys.exit(1)
    
    input_file = Path(sys.argv[1])
    
    if not input_file.exists():
        print(f"Error: File {input_file} not found.")
        sys.exit(1)
    
    # Load text content
    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Chunk the text
    chunks = chunk_text(text)
    
    # Load the sentence transformer model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Generate embeddings with progress bar
    embeddings = []
    for chunk in tqdm(chunks, desc="Generating embeddings"):
        embedding = model.encode(chunk)
        embeddings.append(embedding)
    
    # Convert to numpy array
    embeddings_array = np.array(embeddings)
    
    # Create data directory if it doesn't exist
    data_dir = Path('data')
    data_dir.mkdir(exist_ok=True)
    
    # Save chunks and embeddings
    with open(data_dir / 'chunks.pkl', 'wb') as f:
        pickle.dump(chunks, f)
    
    np.save(data_dir / 'embeddings.npy', embeddings_array)
    
    # Print summary
    print(f"\nCompleted!")
    print(f"Total number of text chunks created: {len(chunks)}")
    print(f"Shape of embeddings array: {embeddings_array.shape}")


if __name__ == "__main__":
    main()