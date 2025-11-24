#!/usr/bin/env python3
"""
PDF Text Extraction and Cleaning Script

Usage:
    python src/extract_and_clean.py data/hr_policy.pdf
"""

import sys
import re
import unicodedata
from pathlib import Path

def extract_with_pymupdf(pdf_path):
    """Extract text using PyMuPDF (fitz)"""
    import fitz
    doc = fitz.open(pdf_path)
    text_pages = []
    for page in doc:
        text_pages.append(page.get_text())
    doc.close()
    return text_pages

def extract_with_pdfminer(pdf_path):
    """Extract text using pdfminer.six as fallback"""
    from pdfminer.high_level import extract_text_to_fp
    from pdfminer.layout import LAParams
    from io import StringIO
    
    with open(pdf_path, 'rb') as fp:
        output_string = StringIO()
        extract_text_to_fp(fp, output_string, laparams=LAParams())
        return [output_string.getvalue()]

def clean_text(text):
    """Clean extracted text"""
    # Remove page numbers (standalone numbers)
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
    
    # Remove common headers/footers patterns
    text = re.sub(r'\n\s*(Page \d+|CONFIDENTIAL|PROPRIETARY).*?\n', '\n', text, flags=re.IGNORECASE)
    
    # Normalize Unicode
    text = unicodedata.normalize('NFKD', text)
    
    # Collapse whitespace
    text = re.sub(r'\n\s*\n', '\n\n', text)  # Multiple newlines to double
    text = re.sub(r'[ \t]+', ' ', text)      # Multiple spaces/tabs to single space
    text = text.strip()
    
    return text

def main():
    if len(sys.argv) != 2:
        print("Usage: python src/extract_and_clean.py data/hr_policy.pdf")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    if not Path(pdf_path).exists():
        print(f"Error: File {pdf_path} not found")
        sys.exit(1)
    
    # Extract text with fallback
    try:
        print("Extracting text with PyMuPDF...")
        text_pages = extract_with_pymupdf(pdf_path)
    except Exception as e:
        print(f"PyMuPDF failed: {e}")
        print("Falling back to pdfminer.six...")
        try:
            text_pages = extract_with_pdfminer(pdf_path)
        except Exception as e:
            print(f"Both extraction methods failed: {e}")
            sys.exit(1)
    
    # Clean and combine text
    cleaned_pages = [clean_text(page) for page in text_pages]
    final_text = '\n\n'.join(cleaned_pages)
    
    # Save cleaned text
    output_path = Path(pdf_path).stem + '_clean.txt'
    output_file = Path('data') / output_path
    output_file.parent.mkdir(exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(final_text)
    
    # Print results
    print(f"Total characters: {len(final_text)}")
    print(f"Saved to: {output_file}")
    print(f"\nFirst 500 characters:")
    print("-" * 50)
    print(final_text[:500])

if __name__ == "__main__":
    main()