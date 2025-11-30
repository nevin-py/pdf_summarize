"""
Document Parser Module
Handles extraction of text from PDF and DOCX files with proper paragraph preservation.
"""

import re
from pathlib import Path
from typing import Optional, List, Tuple
from dataclasses import dataclass

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

from PyPDF2 import PdfReader
from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT


@dataclass
class ExtractedParagraph:
    """Represents an extracted paragraph with metadata."""
    text: str
    page_number: Optional[int] = None
    is_heading: bool = False
    heading_level: int = 0
    style: Optional[str] = None


@dataclass
class ExtractedDocument:
    """Represents the fully extracted document."""
    paragraphs: List[ExtractedParagraph]
    metadata: dict
    raw_text: str


class DocumentParser:
    """Parse PDF and DOCX documents with intelligent text extraction."""

    SUPPORTED_EXTENSIONS = {'.pdf', '.docx'}
    
    # Patterns that indicate headings
    HEADING_PATTERNS = [
        r'^(CHAPTER|Chapter|SECTION|Section|PART|Part)\s+[\dIVXivx]+',
        r'^[\dIVXivx]+\.\s+[A-Z]',  # "1. Introduction" or "I. Introduction"
        r'^[A-Z][A-Z\s]{2,}$',  # ALL CAPS (at least 3 chars)
        r'^(Abstract|Introduction|Conclusion|Summary|References|Bibliography|Acknowledgments?)$',
        r'^(Methods?|Results?|Discussion|Background|Literature\s+Review|Related\s+Work)$',
        r'^(Appendix|Index|Preface|Foreword|Prologue|Epilogue)',
    ]

    def __init__(self, file_path: str):
        """Initialize the document parser."""
        self.file_path = Path(file_path)
        self._validate_file()
        self._heading_regex = re.compile(
            '|'.join(self.HEADING_PATTERNS),
            re.IGNORECASE | re.MULTILINE
        )

    def _validate_file(self) -> None:
        """Validate that the file exists and is supported."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")

        if self.file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {self.file_path.suffix}. "
                f"Supported formats: {', '.join(self.SUPPORTED_EXTENSIONS)}"
            )

    def extract(self) -> ExtractedDocument:
        """
        Extract the document with paragraph structure preserved.
        
        Returns:
            ExtractedDocument with paragraphs and metadata
        """
        suffix = self.file_path.suffix.lower()

        if suffix == '.pdf':
            return self._extract_from_pdf()
        elif suffix == '.docx':
            return self._extract_from_docx()

        raise ValueError(f"Unsupported format: {suffix}")

    def extract_text(self) -> str:
        """Legacy method - returns just the text."""
        doc = self.extract()
        return doc.raw_text

    def _extract_from_pdf(self) -> ExtractedDocument:
        """Extract text from PDF with proper paragraph detection."""
        if PDFPLUMBER_AVAILABLE:
            return self._extract_pdf_with_pdfplumber()
        else:
            return self._extract_pdf_with_pypdf2()

    def _extract_pdf_with_pdfplumber(self) -> ExtractedDocument:
        """Use pdfplumber for better text extraction."""
        paragraphs = []
        all_text_parts = []
        
        with pdfplumber.open(str(self.file_path)) as pdf:
            metadata = {
                "filename": self.file_path.name,
                "file_size": self.file_path.stat().st_size,
                "format": ".pdf",
                "page_count": len(pdf.pages),
            }
            
            # Extract PDF metadata if available
            if pdf.metadata:
                metadata["title"] = pdf.metadata.get("Title", "")
                metadata["author"] = pdf.metadata.get("Author", "")
            
            for page_num, page in enumerate(pdf.pages, 1):
                # Extract text with layout preservation
                text = page.extract_text(
                    layout=True,
                    x_tolerance=3,
                    y_tolerance=3
                )
                
                if not text:
                    continue
                
                # Process the page text into paragraphs
                page_paragraphs = self._process_page_text(text, page_num)
                paragraphs.extend(page_paragraphs)
                all_text_parts.append(f"[Page {page_num}]\n{text}")
        
        # Clean up and merge paragraphs that were split across pages
        paragraphs = self._merge_split_paragraphs(paragraphs)
        
        return ExtractedDocument(
            paragraphs=paragraphs,
            metadata=metadata,
            raw_text="\n\n".join(all_text_parts)
        )

    def _extract_pdf_with_pypdf2(self) -> ExtractedDocument:
        """Fallback extraction using PyPDF2."""
        paragraphs = []
        all_text_parts = []
        
        reader = PdfReader(str(self.file_path))
        
        metadata = {
            "filename": self.file_path.name,
            "file_size": self.file_path.stat().st_size,
            "format": ".pdf",
            "page_count": len(reader.pages),
        }
        
        if reader.metadata:
            metadata["title"] = reader.metadata.get("/Title", "")
            metadata["author"] = reader.metadata.get("/Author", "")
        
        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if not text:
                continue
            
            page_paragraphs = self._process_page_text(text, page_num)
            paragraphs.extend(page_paragraphs)
            all_text_parts.append(f"[Page {page_num}]\n{text}")
        
        paragraphs = self._merge_split_paragraphs(paragraphs)
        
        return ExtractedDocument(
            paragraphs=paragraphs,
            metadata=metadata,
            raw_text="\n\n".join(all_text_parts)
        )

    def _process_page_text(self, text: str, page_num: int) -> List[ExtractedParagraph]:
        """Process page text into structured paragraphs."""
        paragraphs = []
        
        # Clean up common PDF artifacts
        text = self._clean_pdf_text(text)
        
        # Split into potential paragraphs
        # Look for double newlines, or single newlines followed by indentation/caps
        raw_paragraphs = re.split(r'\n\s*\n', text)
        
        for raw_para in raw_paragraphs:
            raw_para = raw_para.strip()
            if not raw_para:
                continue
            
            # Further split if we detect multiple paragraphs joined
            sub_paragraphs = self._detect_joined_paragraphs(raw_para)
            
            for para_text in sub_paragraphs:
                para_text = para_text.strip()
                if not para_text or len(para_text) < 3:
                    continue
                
                # Detect if this is a heading
                is_heading, level = self._detect_heading(para_text)
                
                paragraphs.append(ExtractedParagraph(
                    text=para_text,
                    page_number=page_num,
                    is_heading=is_heading,
                    heading_level=level
                ))
        
        return paragraphs

    def _clean_pdf_text(self, text: str) -> str:
        """Clean up common PDF extraction artifacts."""
        # Fix hyphenation at line breaks
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
        
        # Remove page numbers that appear alone
        text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
        
        # Fix multiple spaces
        text = re.sub(r'[ \t]+', ' ', text)
        
        # Remove header/footer patterns (repeated on many pages)
        # This is a simple heuristic - lines at very top/bottom that are short
        lines = text.split('\n')
        if len(lines) > 3:
            # Remove potential headers (first line if very short)
            if len(lines[0].strip()) < 50 and not lines[0].strip().endswith('.'):
                lines = lines[1:]
            # Remove potential footers (last line if very short)
            if lines and len(lines[-1].strip()) < 50 and not lines[-1].strip().endswith('.'):
                lines = lines[:-1]
        text = '\n'.join(lines)
        
        return text

    def _detect_joined_paragraphs(self, text: str) -> List[str]:
        """Detect and split paragraphs that were incorrectly joined."""
        # Look for patterns like: sentence ending, then new sentence starting
        # with capital letter after single newline
        
        # Split on newline followed by capital letter (likely new paragraph)
        parts = re.split(r'(?<=[.!?])\s*\n(?=[A-Z])', text)
        
        result = []
        for part in parts:
            # Also check for numbered lists or bullet points
            sub_parts = re.split(r'\n(?=[\d•●○■]\s*\.?\s+[A-Z])', part)
            result.extend(sub_parts)
        
        return result

    def _detect_heading(self, text: str) -> Tuple[bool, int]:
        """Detect if text is a heading and estimate its level."""
        text = text.strip()
        
        # Check against known patterns
        if self._heading_regex.match(text):
            # Determine level based on pattern
            if re.match(r'^(CHAPTER|Chapter|PART|Part)', text, re.IGNORECASE):
                return True, 1
            elif re.match(r'^(SECTION|Section)', text, re.IGNORECASE):
                return True, 2
            elif re.match(r'^\d+\.\s+', text):
                return True, 2
            else:
                return True, 3
        
        # Heuristic: short, no ending punctuation, mostly capitalized
        if (len(text) < 100 and 
            not text.endswith(('.', ',', ':', ';', '?', '!')) and
            text[0].isupper()):
            
            words = text.split()
            if len(words) <= 10:
                # Check if it looks like a title
                caps_ratio = sum(1 for w in words if w[0].isupper()) / len(words)
                if caps_ratio > 0.5 or text.isupper():
                    return True, 3
        
        return False, 0

    def _merge_split_paragraphs(self, paragraphs: List[ExtractedParagraph]) -> List[ExtractedParagraph]:
        """Merge paragraphs that were split across pages."""
        if not paragraphs:
            return paragraphs
        
        merged = []
        i = 0
        
        while i < len(paragraphs):
            current = paragraphs[i]
            
            # If current paragraph doesn't end with sentence-ending punctuation
            # and next paragraph starts with lowercase, they might be split
            if (i + 1 < len(paragraphs) and 
                not current.is_heading and
                not paragraphs[i + 1].is_heading and
                current.text and paragraphs[i + 1].text):
                
                current_ends_mid_sentence = not current.text.rstrip()[-1] in '.!?"\''
                next_starts_lowercase = paragraphs[i + 1].text[0].islower()
                
                if current_ends_mid_sentence and next_starts_lowercase:
                    # Merge them
                    merged_text = current.text.rstrip() + ' ' + paragraphs[i + 1].text.lstrip()
                    merged.append(ExtractedParagraph(
                        text=merged_text,
                        page_number=current.page_number,
                        is_heading=False,
                        heading_level=0
                    ))
                    i += 2
                    continue
            
            merged.append(current)
            i += 1
        
        return merged

    def _extract_from_docx(self) -> ExtractedDocument:
        """Extract text from DOCX with style-aware paragraph detection."""
        doc = Document(str(self.file_path))
        paragraphs = []
        all_text_parts = []
        
        metadata = {
            "filename": self.file_path.name,
            "file_size": self.file_path.stat().st_size,
            "format": ".docx",
        }
        
        # Extract core properties if available
        try:
            if doc.core_properties:
                metadata["title"] = doc.core_properties.title or ""
                metadata["author"] = doc.core_properties.author or ""
        except Exception:
            pass
        
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            
            # Detect heading based on style
            is_heading = False
            heading_level = 0
            style_name = para.style.name if para.style else ""
            
            if style_name:
                if 'Heading' in style_name or 'Title' in style_name:
                    is_heading = True
                    # Extract level from style name (e.g., "Heading 1" -> 1)
                    level_match = re.search(r'\d+', style_name)
                    heading_level = int(level_match.group()) if level_match else 1
            
            # Also check for manual heading detection
            if not is_heading:
                is_heading, heading_level = self._detect_heading(text)
            
            paragraphs.append(ExtractedParagraph(
                text=text,
                page_number=None,
                is_heading=is_heading,
                heading_level=heading_level,
                style=style_name
            ))
            all_text_parts.append(text)
        
        # Also extract text from tables
        for table in doc.tables:
            table_rows = []
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    table_rows.append(row_text)
            
            if table_rows:
                table_text = "\n".join(table_rows)
                paragraphs.append(ExtractedParagraph(
                    text=f"[Table]\n{table_text}",
                    page_number=None,
                    is_heading=False,
                    heading_level=0
                ))
                all_text_parts.append(table_text)
        
        metadata["paragraph_count"] = len(paragraphs)
        
        return ExtractedDocument(
            paragraphs=paragraphs,
            metadata=metadata,
            raw_text="\n\n".join(all_text_parts)
        )

    def get_metadata(self) -> dict:
        """Get document metadata."""
        doc = self.extract()
        return doc.metadata


def parse_document(file_path: str) -> Tuple[ExtractedDocument, dict]:
    """
    Convenience function to parse a document.
    
    Returns:
        Tuple of (ExtractedDocument, metadata)
    """
    parser = DocumentParser(file_path)
    doc = parser.extract()
    return doc, doc.metadata
