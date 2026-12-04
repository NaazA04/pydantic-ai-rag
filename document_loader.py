"""Document loading, text extraction, and chunking utilities for PDF and TXT files."""

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


def extract_text_from_pdf(file_bytes: bytes, filename: str = "document.pdf") -> str:
    """Extract text from a PDF byte stream using PyPDF.

    Args:
        file_bytes: Raw bytes of the PDF file.
        filename: Original filename for clearer error messages.

    Returns:
        Extracted text content joined across pages.

    Raises:
        ValueError: If the PDF is invalid, corrupted, or contains no extractable text.
    """
    if not file_bytes:
        raise ValueError(f"'{filename}' is empty.")

    try:
        reader = PdfReader(BytesIO(file_bytes))
    except (PdfReadError, Exception) as exc:
        raise ValueError(f"Could not read PDF '{filename}': {exc}") from exc

    if reader.is_encrypted:
        raise ValueError(f"PDF '{filename}' is password-protected and cannot be read.")

    pages_text: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text.strip())

    full_text = "\n\n".join(pages_text).strip()
    if not full_text:
        raise ValueError(
            f"No readable text found in '{filename}'. "
            "It may be an empty or scanned image-only PDF."
        )

    return full_text


def extract_text_from_txt(file_bytes: bytes, filename: str = "document.txt") -> str:
    """Extract text from a TXT byte stream.

    Args:
        file_bytes: Raw bytes of the text file.
        filename: Original filename for clearer error messages.

    Returns:
        Decoded text content.

    Raises:
        ValueError: If the file is empty or cannot be decoded as text.
    """
    if not file_bytes:
        raise ValueError(f"'{filename}' is empty.")

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = file_bytes.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            text = ""
    else:
        raise ValueError(f"Could not decode text file '{filename}'.")

    if not text:
        raise ValueError(f"'{filename}' contains only whitespace.")

    return text


def extract_text(file_obj: BinaryIO, filename: str) -> str:
    """Extract text from an uploaded PDF or TXT file object.

    Args:
        file_obj: File-like object supporting .read() and optional .seek().
        filename: Name of the uploaded file.

    Returns:
        Extracted plain text.

    Raises:
        ValueError: If the file extension is unsupported or extraction fails.
    """
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    file_bytes = file_obj.read()

    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        return extract_text_from_pdf(file_bytes, filename=filename)
    if extension == ".txt":
        return extract_text_from_txt(file_bytes, filename=filename)

    raise ValueError(
        f"Unsupported file format '{extension}' for '{filename}'. "
        "Only PDF and TXT files are supported."
    )


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping chunks, preferring natural word boundaries.

    Args:
        text: Input text to split.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of non-empty text chunks.

    Raises:
        ValueError: If chunk parameters are invalid or input text is empty.
    """
    cleaned = " ".join(text.split())
    if not cleaned:
        raise ValueError("Cannot chunk empty text.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Try to avoid cutting in the middle of a word
        if end < text_len:
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start + chunk_size // 2:
                end = last_space

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        start = max(end - chunk_overlap, start + 1)

    return chunks
