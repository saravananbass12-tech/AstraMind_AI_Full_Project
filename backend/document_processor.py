import os
import io
from pypdf import PdfReader
from docx import Document
import pandas as pd
from PIL import Image
from google.genai import types

def extract_text(file_name, file_data, gemini_client=None):
    """
    பல்வேறு வகையான ஃபைல்களில் இருந்து உரையைப் பிரித்தெடுக்கும்.
    Image என்றால் Gemini Vision API-ஐப் பயன்படுத்தும்.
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
            # Gemini Vision மூலம் இமேஜைப் படித்தல்
            if gemini_client:
                image = Image.open(io.BytesIO(file_data))
                
                prompt = """
                Extract all the readable text from this image. 
                If it's a chart or diagram, describe the key information and relationships shown.
                Output only the extracted text and description.
                """
                
                response = gemini_client.models.generate_content(
                    model="models/gemini-1.5-flash",
                    contents=[prompt, image]
                )
                text = response.text
            else:
                text = "Image processing requires Gemini API connection."
            
    except Exception as e:
        print(f"Error extracting text from {file_name}: {e}")

    return text


def split_document(text, chunk_size=1000, overlap=100):
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks
