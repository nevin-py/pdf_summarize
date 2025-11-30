"""
Output Formatter Module
Handles formatting of summaries into readable Markdown and other formats.
"""

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any


@dataclass
class ChunkSummary:
    """A summary of a single chunk."""
    chunk_number: int
    total_chunks: int
    section_title: Optional[str]
    original_word_count: int
    summary: str
    page_reference: Optional[str] = None


@dataclass
class DocumentSummary:
    """Complete document summary with metadata."""
    filename: str
    total_chunks: int
    total_original_words: int
    total_summary_words: int
    compression_ratio: float
    created_at: str
    model_used: str
    chunk_summaries: List[ChunkSummary]
    document_metadata: Dict[str, Any]


class OutputFormatter:
    """Format summaries into various output formats."""

    def __init__(self):
        """Initialize the output formatter."""
        pass

    def create_document_summary(
        self,
        filename: str,
        chunk_summaries: List[ChunkSummary],
        metadata: Dict[str, Any],
        model: str
    ) -> DocumentSummary:
        """
        Create a complete document summary object.

        Args:
            filename: Name of the source file
            chunk_summaries: List of individual chunk summaries
            metadata: Document metadata
            model: The model used for summarization

        Returns:
            DocumentSummary object
        """
        total_original = sum(cs.original_word_count for cs in chunk_summaries)
        total_summary = sum(len(cs.summary.split()) for cs in chunk_summaries)

        compression_ratio = (
            total_original / total_summary if total_summary > 0 else 0
        )

        return DocumentSummary(
            filename=filename,
            total_chunks=len(chunk_summaries),
            total_original_words=total_original,
            total_summary_words=total_summary,
            compression_ratio=round(compression_ratio, 2),
            created_at=datetime.now().isoformat(),
            model_used=model,
            chunk_summaries=chunk_summaries,
            document_metadata=metadata
        )

    def to_markdown(self, doc_summary: DocumentSummary) -> str:
        """
        Format the document summary as Markdown.

        Args:
            doc_summary: The DocumentSummary to format

        Returns:
            Markdown formatted string
        """
        lines = []

        # Header
        lines.append(f"# Summary: {doc_summary.filename}")
        lines.append("")

        # Metadata section
        lines.append("## Document Information")
        lines.append("")
        lines.append(f"- **Source File:** {doc_summary.filename}")
        lines.append(f"- **Generated:** {self._format_datetime(doc_summary.created_at)}")
        lines.append(f"- **Model Used:** {doc_summary.model_used}")
        lines.append(f"- **Total Sections:** {doc_summary.total_chunks}")
        lines.append(f"- **Original Word Count:** {doc_summary.total_original_words:,}")
        lines.append(f"- **Summary Word Count:** {doc_summary.total_summary_words:,}")
        lines.append(f"- **Compression Ratio:** {doc_summary.compression_ratio}:1")

        # Additional metadata if available
        if doc_summary.document_metadata:
            if doc_summary.document_metadata.get("page_count"):
                lines.append(f"- **Page Count:** {doc_summary.document_metadata['page_count']}")
            if doc_summary.document_metadata.get("author"):
                lines.append(f"- **Author:** {doc_summary.document_metadata['author']}")
            if doc_summary.document_metadata.get("title"):
                lines.append(f"- **Title:** {doc_summary.document_metadata['title']}")

        lines.append("")
        lines.append("---")
        lines.append("")

        # Table of Contents (if there are section titles)
        titled_sections = [
            cs for cs in doc_summary.chunk_summaries if cs.section_title
        ]
        if titled_sections:
            lines.append("## Table of Contents")
            lines.append("")
            for cs in doc_summary.chunk_summaries:
                if cs.section_title:
                    anchor = self._to_anchor(f"section-{cs.chunk_number}")
                    lines.append(f"- [{cs.section_title}](#{anchor})")
                else:
                    anchor = self._to_anchor(f"section-{cs.chunk_number}")
                    lines.append(f"- [Section {cs.chunk_number}](#{anchor})")
            lines.append("")
            lines.append("---")
            lines.append("")

        # Individual section summaries
        lines.append("## Summary Content")
        lines.append("")

        for cs in doc_summary.chunk_summaries:
            # Section header
            if cs.section_title:
                lines.append(f"### {cs.section_title}")
            else:
                lines.append(f"### Section {cs.chunk_number} of {cs.total_chunks}")

            # Page reference if available
            if cs.page_reference:
                lines.append(f"*{cs.page_reference}*")

            lines.append("")

            # Summary content
            lines.append(cs.summary)
            lines.append("")

            # Section stats
            lines.append(
                f"> 📊 *Original: {cs.original_word_count} words → "
                f"Summary: {len(cs.summary.split())} words*"
            )
            lines.append("")
            lines.append("---")
            lines.append("")

        # Footer
        lines.append("*Generated by PDF/DOCX Summarizer using Ollama*")

        return "\n".join(lines)

    def to_json(self, doc_summary: DocumentSummary) -> str:
        """
        Format the document summary as JSON.

        Args:
            doc_summary: The DocumentSummary to format

        Returns:
            JSON formatted string
        """
        # Convert dataclass to dict
        data = {
            "filename": doc_summary.filename,
            "total_chunks": doc_summary.total_chunks,
            "total_original_words": doc_summary.total_original_words,
            "total_summary_words": doc_summary.total_summary_words,
            "compression_ratio": doc_summary.compression_ratio,
            "created_at": doc_summary.created_at,
            "model_used": doc_summary.model_used,
            "document_metadata": doc_summary.document_metadata,
            "summaries": [
                {
                    "chunk_number": cs.chunk_number,
                    "section_title": cs.section_title,
                    "page_reference": cs.page_reference,
                    "original_word_count": cs.original_word_count,
                    "summary_word_count": len(cs.summary.split()),
                    "summary": cs.summary
                }
                for cs in doc_summary.chunk_summaries
            ]
        }

        return json.dumps(data, indent=2, ensure_ascii=False)

    def to_plain_text(self, doc_summary: DocumentSummary) -> str:
        """
        Format the document summary as plain text.

        Args:
            doc_summary: The DocumentSummary to format

        Returns:
            Plain text formatted string
        """
        lines = []

        # Header
        lines.append("=" * 60)
        lines.append(f"SUMMARY: {doc_summary.filename}")
        lines.append("=" * 60)
        lines.append("")

        # Stats
        lines.append(f"Generated: {self._format_datetime(doc_summary.created_at)}")
        lines.append(f"Model: {doc_summary.model_used}")
        lines.append(f"Sections: {doc_summary.total_chunks}")
        lines.append(
            f"Words: {doc_summary.total_original_words} → {doc_summary.total_summary_words} "
            f"({doc_summary.compression_ratio}:1 compression)"
        )
        lines.append("")
        lines.append("-" * 60)
        lines.append("")

        # Summaries
        for cs in doc_summary.chunk_summaries:
            if cs.section_title:
                lines.append(f"[{cs.chunk_number}/{cs.total_chunks}] {cs.section_title}")
            else:
                lines.append(f"[Section {cs.chunk_number} of {cs.total_chunks}]")

            if cs.page_reference:
                lines.append(f"({cs.page_reference})")

            lines.append("")
            lines.append(cs.summary)
            lines.append("")
            lines.append("-" * 60)
            lines.append("")

        return "\n".join(lines)

    def save_summary(
        self,
        doc_summary: DocumentSummary,
        output_path: str,
        format: str = "markdown"
    ) -> str:
        """
        Save the summary to a file.

        Args:
            doc_summary: The DocumentSummary to save
            output_path: Path to save the file (without extension)
            format: Output format ("markdown", "json", "text")

        Returns:
            Path to the saved file
        """
        format_handlers = {
            "markdown": (self.to_markdown, ".md"),
            "md": (self.to_markdown, ".md"),
            "json": (self.to_json, ".json"),
            "text": (self.to_plain_text, ".txt"),
            "txt": (self.to_plain_text, ".txt"),
        }

        if format.lower() not in format_handlers:
            raise ValueError(
                f"Unsupported format: {format}. "
                f"Supported formats: {list(format_handlers.keys())}"
            )

        formatter, extension = format_handlers[format.lower()]
        content = formatter(doc_summary)

        # Ensure output path has correct extension
        output_path = Path(output_path)
        if output_path.suffix.lower() != extension:
            output_path = output_path.with_suffix(extension)

        output_path.write_text(content, encoding="utf-8")

        return str(output_path)

    def _format_datetime(self, iso_string: str) -> str:
        """Format ISO datetime string to human-readable format."""
        try:
            dt = datetime.fromisoformat(iso_string)
            return dt.strftime("%B %d, %Y at %I:%M %p")
        except Exception:
            return iso_string

    def _to_anchor(self, text: str) -> str:
        """Convert text to a valid Markdown anchor."""
        return text.lower().replace(" ", "-").replace(":", "").replace("/", "")
