import io
import json
import pytest
from unittest.mock import MagicMock
from docx import Document
from pipeline import extract_text_from_file, analyze_document_text, DocumentProcessingError


def test_extract_text_from_valid_docx():
    """Test 1: Extracts text accurately from a valid .docx stream."""
    doc = Document()
    doc.add_paragraph("Supplier Agreement between Nairobi Logistics Ltd and Vendor X.")
    doc.add_paragraph("Payment due within 30 days of invoice.")
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)

    extracted = extract_text_from_file(buffer, "contract.docx")
    assert "Nairobi Logistics Ltd" in extracted
    assert "30 days" in extracted


def test_reject_unsupported_file_extension():
    """Test 2: Raises DocumentProcessingError for unsupported file types."""
    fake_stream = io.BytesIO(b"some plain text data")
    with pytest.raises(DocumentProcessingError) as exc:
        extract_text_from_file(fake_stream, "notes.txt")
    assert "Unsupported file format" in str(exc.value)


def test_analyze_document_text_structured_output():
    """Test 3: Parses mocked OpenAI JSON output into expected dictionary keys."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices[0].message.content = json.dumps({
        "executive_summary": "A 12-month supply agreement.",
        "parties_involved": ["Company A", "Company B"],
        "payment_terms": "Net 30 days via bank transfer.",
        "penalties_and_risks": "2% monthly late fee.",
        "renewal_and_dates": "Renews annually unless 60 days notice is given.",
        "action_items": ["Set calendar reminder 60 days prior to expiry."]
    })
    mock_client.chat.completions.create.return_value = mock_response

    result = analyze_document_text("Sample contract text.", client=mock_client)
    assert result["payment_terms"] == "Net 30 days via bank transfer."
    assert len(result["action_items"]) == 1