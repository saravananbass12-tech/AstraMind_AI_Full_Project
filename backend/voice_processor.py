from google.genai import types

def transcribe_audio(client, model, audio_bytes, mime_type="audio/wav"):
    prompt = "Transcribe the spoken audio accurately. Return only the transcript."
    audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
    response = client.models.generate_content(
        model=model,
        contents=[prompt, audio_part],
    )
    transcript = response.text or ""
    if not transcript.strip():
        raise ValueError("No speech could be transcribed. Please record again.")
    return transcript.strip()
