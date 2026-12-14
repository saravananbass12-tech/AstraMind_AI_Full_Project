<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=rect&color=0:6A11CB,50:2575FC,100:00C9FF&height=220&section=header&text=AstraMind%20AI&fontSize=65&fontColor=ffffff&fontAlignY=42&desc=Autonomous%20Research%20Intelligence%20System&descSize=18&descAlignY=65&animation=fadeIn" />

<br>

<a href="https://astramindaifullproject-4yxzs2ofddwsw4hgzqlape.streamlit.app/">
<img src="https://img.shields.io/badge/🚀_EXPLORE_PROJECT-6A11CB?style=for-the-badge&logoColor=white" />
</a>

</div>



<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=rect&color=0:6A11CB,50:2575FC,100:00C9FF&height=220&section=header&text=AstraMind%20AI&fontSize=65&fontColor=ffffff&fontAlignY=40&desc=Autonomous%20Research%20Intelligence%20System&descSize=18&descAlignY=62&animation=fadeIn" />

<br><br>

<a href="https://astramindaifullproject-4yxzs2ofddwsw4hgzqlape.streamlit.app/">
<img src="https://img.shields.io/badge/🚀_LIVE_DEMO-00C853?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo"/>
</a>

<br><br>

**Discover Knowledge. Accelerate Research.**

</div>



# AstraMind AI – Autonomous Research System

A Streamlit research assistant using Google Gemini API, LangChain, local JSON vector retrieval, document Q&A, image analysis, voice input/output, research discovery and a simple NetworkX knowledge graph.

## Features
- Normal Gemini chat with session conversation context
- PDF, DOCX, TXT and CSV upload
- LangChain Gemini embeddings and retrieval-augmented answers
- Local JSON vector storage (avoids ChromaDB/native DLL dependencies)
- Image understanding with Gemini
- Voice recording and Gemini transcription
- Browser text-to-speech playback
- arXiv and Semantic Scholar search
- NetworkX concept co-occurrence graph
- Local chat history

## Setup (Windows PowerShell)

1. Extract the ZIP.
2. Open PowerShell in the extracted project folder.
3. Create a virtual environment:
   `python -m venv venv`
4. Install packages using the venv Python (activation is not required):
   `.\venv\Scripts\python.exe -m pip install -r requirements.txt`
5. Copy `.env.example` to `.env`.
6. Put your Gemini API key in `.env`:
   `GEMINI_API_KEY=your_actual_key`
7. Run:
   `.\venv\Scripts\python.exe -m streamlit run app.py`

## Notes
- This project deliberately does not use python-docx/lxml for DOCX reading. DOCX extraction uses Python's built-in zipfile and ElementTree.
- Vector embeddings are stored in a local JSON file. This is suitable for a starter/demo project; for large collections use a production vector database.
- The default model is `gemini-3.5-flash-lite` based on the model name returned in the user's API error. Model access can vary by API account. If the API reports that the model is unavailable, change `GEMINI_MODEL` in `.env` to a model enabled for your Gemini API key.
- Audio input support depends on the selected Gemini model/API account and the audio MIME type supplied by the browser.
- Browser speech synthesis requires a supported browser and may use the device's configured voices.
- Scanned PDFs may need OCR; this version extracts selectable PDF text.
- Semantic Scholar may rate-limit requests. Retry later if its API returns 429.
- Keep `.env` private. Never commit or share your API key.
