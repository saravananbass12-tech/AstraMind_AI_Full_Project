import os
import io
from pypdf import PdfReader
from docx import Document
import pandas as pd
from PIL import Image
import pytesseract

def extract_text(file_name, file_data):
    """
    பல்வேறு வகையான ஃபைல்களில் (PDF, DOCX, TXT, CSV, Images) இருந்து உரையைப் பிரித்தெடுக்கும்.
    """
    ext = os.path.splitext(file_name)[1].lower()
    text = ""

    try:
        if ext == '.pdf':
            reader = PdfReader(io.BytesIO(file_data))
            for page in reader.pages:
                text += page.extract_text() + "\n"
                
        elif ext == '.docx':
            doc = Document(io.BytesIO(file_data))
            for para in doc.paragraphs:
                text += para.text + "\n"
                
        elif ext in ['.txt', '.md']:
            text = file_data.decode('utf-8', errors='ignore')
            
        elif ext == '.csv':
            df = pd.read_csv(io.BytesIO(file_data))
            text = df.to_string()
            
        elif ext in ['.png', '.jpg', '.jpeg']:
            # Image-ல் இருந்து உரையைப் படித்தல் (OCR)
            image = Image.open(io.BytesIO(file_data))
            text = pytesseract.image_to_string(image)
            
    except Exception as e:
        print(f"Error extracting text from {file_name}: {e}")

    return text


def split_document(text, chunk_size=1000, overlap=100):
    """உரையை சிறிய துண்டுகளாக (Chunks) பிரித்தல்."""
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks
