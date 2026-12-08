import io
import csv
import zipfile
import xml.etree.ElementTree as ET

from pypdf import PdfReader
from backend.config import CHUNK_SIZE, CHUNK_OVERLAP


# ==========================================
# DOCUMENT TEXT EXTRACTION
# ==========================================

def extract_text(file_name, file_data):

    extension = file_name.lower().rsplit(".", 1)[-1]

    # ======================================
    # PDF PROCESSING
    # ======================================

    if extension == "pdf":

        reader = PdfReader(io.BytesIO(file_data))

        pages = []

        for page in reader.pages:

            page_text = page.extract_text() or ""

            if page_text.strip():
                pages.append(page_text)

        return "\n".join(pages).strip()

    # ======================================
    # DOCX PROCESSING
    # ======================================

    if extension == "docx":

        with zipfile.ZipFile(
            io.BytesIO(file_data), "r"
        ) as archive:

            xml_content = archive.read(
                "word/document.xml"
            )

        root = ET.fromstring(xml_content)

        ns = {
            "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        }

        paragraphs = []

        for paragraph in root.findall(".//w:p", ns):

            words = [
                node.text or ""
                for node in paragraph.findall(".//w:t", ns)
            ]

            paragraph_text = "".join(words).strip()

            if paragraph_text:
                paragraphs.append(paragraph_text)

        return "\n".join(paragraphs).strip()

    # ======================================
    # TXT PROCESSING
    # ======================================

    if extension == "txt":

        try:

            return file_data.decode(
                "utf-8-sig"
            ).strip()

        except UnicodeDecodeError:

            return file_data.decode(
                "latin-1"
            ).strip()

    # ======================================
    # CSV PROCESSING
    # ======================================

    if extension == "csv":

        text_data = file_data.decode(
            "utf-8-sig",
            errors="replace"
        )

        csv_reader = csv.reader(
            io.StringIO(text_data)
        )

        rows = list(csv_reader)

        if not rows:
            return "CSV file is empty."

        # First row contains column names
        headers = rows[0]

        # Remaining rows contain records
        data_rows = [
            row for row in rows[1:]
            if any(value.strip() for value in row)
        ]

        total_records = len(data_rows)
        total_columns = len(headers)

        # Dataset summary
        output = [

            "CSV DATASET SUMMARY",

            f"File Name: {file_name}",

            f"Total Records: {total_records}",

            f"Total Columns: {total_columns}",

            "Column Names: " + ", ".join(headers),

            "",

            "CSV DATA RECORDS:"

        ]

        # Add all CSV records
        for row_number, row in enumerate(
            data_rows,
            start=1
        ):

            row_data = " | ".join(row)

            output.append(
                f"Row {row_number}: {row_data}"
            )

        return "\n".join(output)

    # ======================================
    # UNSUPPORTED FILE
    # ======================================

    raise ValueError(
        "Unsupported file format. "
        "Please upload PDF, DOCX, TXT or CSV."
    )


# ==========================================
# DOCUMENT TEXT SPLITTING
# ==========================================

def split_document(
    text,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
):

    if not text or not text.strip():
        return []

    if (
        chunk_size <= 0
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):

        raise ValueError(
            "Invalid chunk size or overlap."
        )

    chunks = []

    start = 0

    text_length = len(text)

    while start < text_length:

        end = min(
            start + chunk_size,
            text_length
        )

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = end - chunk_overlap

    return chunks
