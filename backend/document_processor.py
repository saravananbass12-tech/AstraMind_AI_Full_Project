import os
import io
from pypdf import PdfReader
from docx import Document
import pandas as pd
from PIL import Image
from google.genai import types

def extract_text(file_name, file_data, gemini_client=None):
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
            # CSV ஃபைலை படித்து, அதன் தரவுகளை உரையாக மாற்றுதல்
            df = pd.read_csv(io.BytesIO(file_data))
            # ஒவ்வொரு வரிசையையும் (Row) உரையாக மாற்று
            for index, row in df.iterrows():
                row_text = " | ".join([f"{col}: {val}" for col, val in row.items()])
                text += row_text + "\n"
            
        elif ext in ['.png', '.jpg', '.jpeg']:
            if gemini_client:
                image = Image.open(io.BytesIO(file_data))
                prompt = "Extract all the readable text from this image. Output only the extracted text."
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
