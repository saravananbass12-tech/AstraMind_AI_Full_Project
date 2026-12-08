import json
import math
import time
import re
from pathlib import Path

from backend.config import VECTOR_PATH


class LocalRAG:
    """
    Local JSON vector database using Gemini embeddings
    through LangChain.
    """

    def __init__(self, embeddings):

        self.embeddings = embeddings

        self.path = Path(VECTOR_PATH)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.documents = self._load()

        # Embedding configuration
        self.batch_size = 10
        self.batch_delay = 5
        self.max_retries = 5

    # --------------------------------------------------
    # LOAD VECTOR DATABASE
    # --------------------------------------------------

    def _load(self):

        if not self.path.exists():
            return []

        try:

            data = json.loads(
                self.path.read_text(
                    encoding="utf-8"
                )
            )

            if isinstance(data, list):
                return data

            return []

        except (json.JSONDecodeError, OSError) as error:

            print(
                f"Vector database loading error: {error}"
            )

            return []

    # --------------------------------------------------
    # SAVE VECTOR DATABASE
    # --------------------------------------------------

    def _save(self):

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.path.write_text(
            json.dumps(
                self.documents,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

    # --------------------------------------------------
    # RETRY DELAY
    # --------------------------------------------------

    def _get_retry_delay(self, error, attempt):

        error_text = str(error)

        match = re.search(
            r"retry in ([\d.]+)s",
            error_text,
            re.IGNORECASE
        )

        if match:

            return float(match.group(1)) + 2

        return min(
            10 * (attempt + 1),
            60
        )

    # --------------------------------------------------
    # EMBEDDING WITH RETRY
    # --------------------------------------------------

    def _embed_batch_with_retry(self, batch):

        for attempt in range(self.max_retries):

            try:

                vectors = self.embeddings.embed_documents(
                    batch
                )

                return vectors

            except Exception as error:

                error_text = str(error).lower()

                is_rate_limit = (
                    "429" in error_text
                    or "resource_exhausted" in error_text
                    or "quota" in error_text
                )

                if not is_rate_limit:
                    raise

                if attempt == self.max_retries - 1:
                    raise

                wait_time = self._get_retry_delay(
                    error,
                    attempt
                )

                print(
                    "Gemini embedding rate limit reached. "
                    f"Retrying in {wait_time:.1f} seconds..."
                )

                time.sleep(wait_time)

        return []

    # --------------------------------------------------
    # ADD DOCUMENT CHUNKS
    # --------------------------------------------------

    def add_chunks(self, source, chunks):

        if not chunks:
            return 0

        print(
            f"\nProcessing document: {source}"
        )

        print(
            f"Total chunks: {len(chunks)}"
        )

        new_documents = []

        total_batches = math.ceil(
            len(chunks) / self.batch_size
        )

        # Process chunks in batches
        for batch_number, start in enumerate(
            range(
                0,
                len(chunks),
                self.batch_size
            ),
            start=1
        ):

            batch = chunks[
                start:start + self.batch_size
            ]

            print(
                f"Embedding batch "
                f"{batch_number}/{total_batches}..."
            )

            vectors = self._embed_batch_with_retry(
                batch
            )

            if len(vectors) != len(batch):

                raise ValueError(
                    "Embedding count does not match "
                    "the number of document chunks."
                )

            # Store generated embeddings
            for text, vector in zip(
                batch,
                vectors
            ):

                new_documents.append({

                    "source": source,

                    "text": text,

                    "embedding": vector

                })

            # Pause between batches
            if batch_number < total_batches:

                time.sleep(
                    self.batch_delay
                )

        # Replace old document after successful embedding
        self.documents = [
            doc
            for doc in self.documents
            if doc.get("source") != source
        ]

        self.documents.extend(
            new_documents
        )

        self._save()

        print(
            f"Successfully indexed "
            f"{len(new_documents)} chunks."
        )

        return len(new_documents)

    # --------------------------------------------------
    # COSINE SIMILARITY
    # --------------------------------------------------

    @staticmethod
    def _cosine(a, b):

        if len(a) != len(b):
            return 0.0

        dot = sum(
            x * y
            for x, y in zip(a, b)
        )

        na = math.sqrt(
            sum(x * x for x in a)
        )

        nb = math.sqrt(
            sum(y * y for y in b)
        )

        if na == 0 or nb == 0:
            return 0.0

        return dot / (na * nb)

    # --------------------------------------------------
    # SEARCH DOCUMENTS
    # --------------------------------------------------

    def search(self, query, top_k=5):

        if not query or not query.strip():
            return []

        if not self.documents:
            return []

        query_vector = self.embeddings.embed_query(
            query.strip()
        )

        scored = []

        for doc in self.documents:

            try:

                score = self._cosine(
                    query_vector,
                    doc["embedding"]
                )

                scored.append({

                    "source": doc.get(
                        "source",
                        "Unknown source"
                    ),

                    "text": doc.get(
                        "text",
                        ""
                    ),

                    "score": score

                })

            except (KeyError, TypeError, ValueError) as error:

                print(
                    f"Skipping invalid vector record: {error}"
                )

        return sorted(
            scored,
            key=lambda item: item["score"],
            reverse=True
        )[:top_k]


# ======================================================
# DOCUMENT QUESTION ANSWERING
# ======================================================

def answer_with_context(
    chat_model,
    question,
    results
):
    """
    Generate answers using retrieved document chunks.
    """

    if not results:

        return (
            "No relevant document information found."
        )

    context_parts = []

    for index, item in enumerate(
        results,
        start=1
    ):

        source = item.get(
            "source",
            "Unknown source"
        )

        content = item.get(
            "text",
            ""
        )

        context_parts.append(
            f"""
Document Chunk {index}
Source: {source}

Content:
{content}
"""
        )

    context = "\n\n".join(
        context_parts
    )

    prompt = f"""
You are AstraMind AI, an intelligent
document question-answering assistant.

Answer the user's question using the
provided document context.

Instructions:

1. Use only the provided document information.
2. Give clear and accurate answers.
3. Use bullet points when appropriate.
4. Do not invent missing information.
5. If the answer is not available in the
   context, clearly say so.
6. Mention relevant values and records
   when they are available.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = chat_model.invoke(
        prompt
    )

    return response
