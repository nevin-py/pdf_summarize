#!/usr/bin/env python3
"""
PDF/DOCX Summarizer - Main Application
Summarizes documents using Ollama with Gemma3:4b model.
"""

import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.document_parser import DocumentParser, ExtractedDocument
from src.text_chunker import SemanticTextChunker, TextChunk
from src.ollama_integration import OllamaManager
from src.output_formatter import OutputFormatter, ChunkSummary, DocumentSummary

console = Console()


class DocumentType:
    """Document type detection for specialized summarization."""
    BOOK = "book"
    SCIENTIFIC = "scientific"
    GENERAL = "general"
    
    # Scientific paper indicators
    SCIENTIFIC_INDICATORS = [
        "abstract", "methodology", "hypothesis", "findings",
        "literature review", "p-value", "statistical", "participants",
        "results", "discussion", "conclusion", "references",
        "doi:", "et al.", "journal", "proceedings"
    ]
    
    # Book indicators
    BOOK_INDICATORS = [
        "chapter", "prologue", "epilogue", "foreword", "preface",
        "part i", "part ii", "part 1", "part 2", "dedication",
        "acknowledgments", "about the author"
    ]
    
    @classmethod
    def detect(cls, text: str, metadata: dict) -> str:
        """Detect document type based on content and metadata."""
        text_lower = text.lower()[:10000]  # Check first 10k chars
        
        # Count indicators
        scientific_score = sum(1 for ind in cls.SCIENTIFIC_INDICATORS if ind in text_lower)
        book_score = sum(1 for ind in cls.BOOK_INDICATORS if ind in text_lower)
        
        # Check metadata
        title = metadata.get("title", "").lower()
        if any(word in title for word in ["journal", "proceedings", "conference"]):
            scientific_score += 3
        
        if scientific_score >= 4:
            return cls.SCIENTIFIC
        elif book_score >= 2:
            return cls.BOOK
        return cls.GENERAL


class DocumentSummarizer:
    """Main document summarization orchestrator with intelligent processing."""

    def __init__(
        self,
        model: str = "gemma3:4b",
        target_chunk_size: int = 1500,
        output_format: str = "markdown",
        document_type: Optional[str] = None,
        summary_style: str = "detailed"
    ):
        """
        Initialize the document summarizer.

        Args:
            model: Ollama model to use
            target_chunk_size: Target characters per chunk
            output_format: Output format (markdown, json, text)
            document_type: Force document type (book, scientific, general) or auto-detect
            summary_style: Summary style (detailed, brief, key_points)
        """
        self.model = model
        self.target_chunk_size = target_chunk_size
        self.output_format = output_format
        self.forced_document_type = document_type
        self.summary_style = summary_style

        self.ollama = OllamaManager(model)
        self.chunker = SemanticTextChunker(
            target_chunk_size=target_chunk_size,
            min_chunk_size=300,
            max_chunk_size=target_chunk_size * 2,
            preserve_paragraphs=True,
            overlap_sentences=1
        )
        self.formatter = OutputFormatter()

    def summarize_document(
        self,
        file_path: str,
        output_path: Optional[str] = None
    ) -> DocumentSummary:
        """
        Summarize a document end-to-end with intelligent processing.

        Args:
            file_path: Path to the document
            output_path: Optional path to save the summary

        Returns:
            DocumentSummary object
        """
        file_path = Path(file_path)

        # Step 1: Parse the document with improved extraction
        console.print(Panel(f"📄 Processing: [bold]{file_path.name}[/bold]"))

        with console.status("[bold blue]Extracting text from document..."):
            parser = DocumentParser(str(file_path))
            extracted_doc = parser.extract()
            metadata = extracted_doc.metadata

        console.print(f"  ✓ Extracted {len(extracted_doc.raw_text):,} characters")
        console.print(f"  ✓ Found {len(extracted_doc.paragraphs)} paragraphs")

        # Step 2: Detect document type
        doc_type = self.forced_document_type or DocumentType.detect(
            extracted_doc.raw_text, metadata
        )
        console.print(f"  ✓ Document type: [cyan]{doc_type}[/cyan]")

        # Step 3: Chunk the text with semantic awareness
        with console.status("[bold blue]Analyzing document structure..."):
            chunks = self.chunker.chunk_document(extracted_doc.raw_text, metadata)

        console.print(f"  ✓ Created {len(chunks)} semantic sections")

        # Step 4: Summarize each chunk with type-specific prompts
        chunk_summaries = []

        console.print("\n[bold]Summarizing sections (preserving substance):[/bold]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console
        ) as progress:
            task = progress.add_task("Summarizing...", total=len(chunks))

            for chunk in chunks:
                section_name = chunk.title or f"Section {chunk.chunk_number}"
                progress.update(task, description=f"Processing: {section_name[:40]}...")

                try:
                    # Use specialized summarization based on document type
                    summary = self._summarize_chunk(chunk, doc_type, file_path.name)

                    chunk_summaries.append(ChunkSummary(
                        chunk_number=chunk.chunk_number,
                        total_chunks=chunk.total_chunks,
                        section_title=chunk.title,
                        original_word_count=chunk.word_count,
                        summary=summary,
                        page_reference=f"Page {chunk.page_start}" if chunk.page_start else None
                    ))

                except Exception as e:
                    console.print(f"\n  [red]⚠ Error summarizing {section_name}: {e}[/red]")
                    chunk_summaries.append(ChunkSummary(
                        chunk_number=chunk.chunk_number,
                        total_chunks=chunk.total_chunks,
                        section_title=chunk.title,
                        original_word_count=chunk.word_count,
                        summary=f"[Error: Could not summarize this section - {e}]",
                        page_reference=None
                    ))

                progress.advance(task)

        # Step 5: Create the document summary
        doc_summary = self.formatter.create_document_summary(
            filename=file_path.name,
            chunk_summaries=chunk_summaries,
            metadata=metadata,
            model=self.model
        )

        # Step 6: Save or display the summary
        if output_path:
            saved_path = self.formatter.save_summary(
                doc_summary, output_path, self.output_format
            )
            console.print(f"\n✓ Summary saved to: [bold green]{saved_path}[/bold green]")
        else:
            # Display to console
            self._display_summary(doc_summary)

        return doc_summary

    def _summarize_chunk(self, chunk: TextChunk, doc_type: str, filename: str) -> str:
        """Summarize a chunk using type-specific methods."""
        section_title = chunk.title or ""
        
        if doc_type == DocumentType.BOOK:
            return self.ollama.summarize_for_book(
                chunk.content,
                chapter_title=section_title
            )
        elif doc_type == DocumentType.SCIENTIFIC:
            # Detect section type for scientific papers
            section_type = self._detect_scientific_section(section_title)
            return self.ollama.summarize_scientific(
                chunk.content,
                section_type=section_type
            )
        else:
            return self.ollama.summarize(
                chunk.content,
                context=f"From document: {filename}",
                section_title=section_title,
                summary_type=self.summary_style
            )

    def _detect_scientific_section(self, title: str) -> str:
        """Detect the type of scientific paper section."""
        title_lower = title.lower() if title else ""
        
        if "abstract" in title_lower:
            return "abstract"
        elif "introduction" in title_lower or "background" in title_lower:
            return "introduction"
        elif "method" in title_lower or "procedure" in title_lower or "materials" in title_lower:
            return "methods"
        elif "result" in title_lower or "finding" in title_lower:
            return "results"
        elif "discussion" in title_lower or "conclusion" in title_lower:
            return "discussion"
        return ""

    def _display_summary(self, doc_summary: DocumentSummary) -> None:
        """Display the summary in the console."""
        console.print("\n")

        # Stats table
        table = Table(title="Summary Statistics", show_header=False)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Document", doc_summary.filename)
        table.add_row("Sections", str(doc_summary.total_chunks))
        table.add_row("Original Words", f"{doc_summary.total_original_words:,}")
        table.add_row("Summary Words", f"{doc_summary.total_summary_words:,}")
        table.add_row("Compression", f"{doc_summary.compression_ratio}:1")
        table.add_row("Model", doc_summary.model_used)

        console.print(table)
        console.print("\n")

        # Display summaries
        for cs in doc_summary.chunk_summaries:
            title = cs.section_title or f"Section {cs.chunk_number}"
            panel_title = f"[bold]{title}[/bold]"
            if cs.page_reference:
                panel_title += f" ({cs.page_reference})"

            console.print(Panel(
                cs.summary,
                title=panel_title,
                subtitle=f"[dim]{cs.original_word_count} → {len(cs.summary.split())} words[/dim]",
                border_style="blue"
            ))
            console.print("")


@click.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option(
    "-o", "--output",
    type=click.Path(),
    help="Output file path (without extension)"
)
@click.option(
    "-f", "--format",
    type=click.Choice(["markdown", "json", "text"]),
    default="markdown",
    help="Output format (default: markdown)"
)
@click.option(
    "-m", "--model",
    default="gemma3:4b",
    help="Ollama model to use (default: gemma3:4b)"
)
@click.option(
    "-c", "--chunk-size",
    default=1500,
    type=int,
    help="Target characters per chunk (default: 1500)"
)
@click.option(
    "-t", "--type",
    "doc_type",
    type=click.Choice(["auto", "book", "scientific", "general"]),
    default="auto",
    help="Document type for specialized summarization (default: auto-detect)"
)
@click.option(
    "-s", "--style",
    type=click.Choice(["detailed", "brief", "key_points"]),
    default="detailed",
    help="Summary style (default: detailed - preserves substance)"
)
@click.option(
    "--skip-check",
    is_flag=True,
    help="Skip Ollama installation check"
)
def main(
    file_path: str,
    output: Optional[str],
    format: str,
    model: str,
    chunk_size: int,
    doc_type: str,
    style: str,
    skip_check: bool
):
    """
    Summarize PDF or DOCX documents using Ollama.

    Creates concentrated summaries that preserve all substantive content
    from books, scientific papers, and other documents.

    FILE_PATH: Path to the PDF or DOCX file to summarize.

    Examples:

        python main.py document.pdf

        python main.py paper.pdf -o summary -t scientific

        python main.py book.docx -o output/summary -t book --style detailed
    """
    console.print(Panel.fit(
        "[bold blue]📚 Document Summarizer[/bold blue]\n"
        "Concentrated summaries that preserve substance",
        border_style="blue"
    ))
    console.print("")

    # Check Ollama setup
    if not skip_check:
        ollama = OllamaManager(model)

        with console.status("[bold]Checking Ollama setup...[/bold]"):
            if not ollama.is_ollama_installed():
                console.print("[yellow]⚠ Ollama is not installed.[/yellow]")

                if click.confirm("Would you like to install it now?"):
                    if not ollama.install_ollama():
                        console.print(ollama.get_installation_instructions())
                        sys.exit(1)
                else:
                    console.print(ollama.get_installation_instructions())
                    sys.exit(1)

        if not ollama.is_ollama_running():
            console.print("[yellow]⚠ Ollama service is not running.[/yellow]")
            console.print("Please start it with: [bold]ollama serve[/bold]")

            if click.confirm("Would you like me to try starting it?"):
                import subprocess
                import time

                try:
                    subprocess.Popen(
                        ["ollama", "serve"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
                    console.print("Waiting for Ollama to start...")
                    time.sleep(5)

                    if not ollama.is_ollama_running():
                        console.print("[red]Failed to start Ollama.[/red]")
                        sys.exit(1)

                    console.print("[green]✓ Ollama started![/green]")
                except Exception as e:
                    console.print(f"[red]Error starting Ollama: {e}[/red]")
                    sys.exit(1)
            else:
                sys.exit(1)

        if not ollama.is_model_available():
            console.print(f"[yellow]⚠ Model {model} is not available.[/yellow]")

            if click.confirm(f"Would you like to download {model}?"):
                console.print(f"Downloading {model}... This may take a while.")
                if not ollama.pull_model():
                    console.print(f"[red]Failed to download {model}.[/red]")
                    sys.exit(1)
                console.print(f"[green]✓ Model {model} downloaded![/green]")
            else:
                sys.exit(1)

        console.print("[green]✓ Ollama is ready![/green]\n")

    # Run summarization
    try:
        # Convert doc_type from CLI
        forced_type = None if doc_type == "auto" else doc_type
        
        summarizer = DocumentSummarizer(
            model=model,
            target_chunk_size=chunk_size,
            output_format=format,
            document_type=forced_type,
            summary_style=style
        )

        doc_summary = summarizer.summarize_document(file_path, output)

        console.print("\n[bold green]✓ Summarization complete![/bold green]")

    except FileNotFoundError as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
