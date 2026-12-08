import os
import time

from google.genai import types


def analyze_image(client, image_data, question="Describe this image."):

    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    prompt = f"""
    You are AstraMind AI, an intelligent image analysis assistant.

    Analyze the uploaded image carefully.

    Answer the following question:

    {question}

    Provide:
    1. Image description
    2. Important objects
    3. Visual details
    4. Main observations
    5. Conclusion

    Give a clear and structured answer.
    """

    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=model,
                contents=[
                    prompt,
                    types.Part.from_bytes(
                        data=image_data,
                        mime_type="image/jpeg"
                    )
                ]
            )

            return response.text or "No image analysis result generated."

        except Exception as error:

            error_text = str(error).lower()

            if "503" in error_text or "unavailable" in error_text:

                if attempt < 2:

                    wait_time = 5 * (attempt + 1)

                    print(
                        f"Gemini temporarily unavailable. "
                        f"Retrying in {wait_time} seconds..."
                    )

                    time.sleep(wait_time)

                    continue

            raise RuntimeError(
                f"Image analysis failed: {error}"
            ) from error

    return "Gemini is temporarily unavailable. Please try again later."
