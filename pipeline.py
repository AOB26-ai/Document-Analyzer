import os
import json
import logging
from logging.handlers import RotatingFileHandler
from pypdf import PdfReader
from docx import Document
from openai import OpenAI, OpenAIError
from dotenv import load_dotenv

load_dotenv()

os.makedirs("logs", exist_ok=True)

logger = logging.getLogger("DocumentAnalyzer")
logger.setLevel(logging.INFO)

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

file_handler = RotatingFileHandler(
    "logs/app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
)
file_handler.setFormatter(formatter)

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


class DocumentProcessingError(Exception):
    """Custom exception for predictable document parsing or AI failures."""
    pass


def extract_text_from_file(file_stream, filename: str) -> str:
    """Step 1: Extract raw text from a PDF or DOCX stream."""
    ext = os.path.splitext(filename)[1].lower()
    logger.info("Starting text extraction for file: %s", filename)

    try:
        if ext == ".pdf":
            reader = PdfReader(file_stream)
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages).strip()
        elif ext == ".docx":
            doc = Document(file_stream)
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            text = "\n".join(paragraphs).strip()
        else:
            logger.warning("Unsupported file extension attempted: %s", ext)
            raise DocumentProcessingError(
                "Unsupported file format. Please upload a .pdf or .docx file."
            )

        if not text:
            logger.warning("No readable text found in %s", filename)
            raise DocumentProcessingError(
                "The uploaded document contains no readable text (it may be a scanned image)."
            )

        logger.info("Successfully extracted %d characters from %s", len(text), filename)
        return text

    except DocumentProcessingError:
        raise
    except Exception as e:
        logger.exception("Failed reading file %s: %s", filename, str(e))
        raise DocumentProcessingError(f"Could not read the document file: {str(e)}")


def analyze_document_text(text: str, client: OpenAI = None) -> dict:
    """Step 2: Run multi-step AI summarization and key-point extraction."""
    if not text or not text.strip():
        raise DocumentProcessingError("Cannot analyze empty document text.")

    api_key = os.getenv("OPENAI_API_KEY")
    if client is None:
        if not api_key:
            logger.error("Missing OPENAI_API_KEY in environment.")
            raise DocumentProcessingError("Server configuration error: Missing API key.")
        client = OpenAI(api_key=api_key)

    # Truncate overly massive docs safely to stay within context limits (~60k chars)
    truncated_text = text[:60000]
    if len(text) > 60000:
        logger.info("Document text truncated from %d to 60,000 characters.", len(text))

    system_prompt = (
        "You are an expert legal and business contract analyst. "
        "Analyze the provided document and return a strict JSON object with these keys:\n"
        "- 'executive_summary': A concise 3-4 sentence plain-English summary.\n"
        "- 'parties_involved': List of organizations or individuals named.\n"
        "- 'payment_terms': Key financial amounts, schedules, and payment conditions.\n"
        "- 'penalties_and_risks': Late fees, termination penalties, or liability clauses.\n"
        "- 'renewal_and_dates': Effective date, expiration date, and auto-renewal notice windows.\n"
        "- 'action_items': List of 3 concrete next steps for the business owner.\n"
        "If a field is not mentioned in the document, state 'Not specified in document'."
    )

    try:
        logger.info("Sending extracted text to OpenAI for structured analysis...")
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={"type": "json_object"},
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Analyze this document:\n\n{truncated_text}"},
            ],
        )

        raw_content = response.choices[0].message.content
        result = json.loads(raw_content)
        logger.info("AI analysis completed and parsed successfully.")
        return result

    except OpenAIError as e:
        logger.exception("OpenAI API failure: %s", str(e))
        raise DocumentProcessingError("AI analysis service encountered an error. Please try again.")
    except json.JSONDecodeError as e:
        logger.exception("Invalid JSON returned by model: %s", str(e))
        raise DocumentProcessingError("Failed to structure the AI analysis output.")


def run_document_pipeline(file_stream, filename: str, client: OpenAI = None) -> dict:
    """Orchestrates Step 1 (Extraction) -> Step 2 (AI Analysis)."""
    extracted_text = extract_text_from_file(file_stream, filename)
    analysis = analyze_document_text(extracted_text, client=client)
    return {
        "filename": filename,
        "character_count": len(extracted_text),
        "analysis": analysis,
    }