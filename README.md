# 📚 PDF/DOCX Document Summarizer

[![CI](https://github.com/nevin-py/pdf_summarize/actions/workflows/ci.yml/badge.svg)](https://github.com/nevin-py/pdf_summarize/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

A Python tool that summarizes PDF and DOCX documents using **Ollama** with the **Gemma3:4b** model. It intelligently chunks documents into sections and provides concise summaries in a readable format.

## Quickstart

If you just want to try the project locally (best-effort, without pulling a model), you can inspect the example output included in `examples/sample_summary.md` — or run the minimal quickstart below.

```bash
# Create and activate a venv (fish shell)
python -m venv venv
. venv/bin/activate.fish

# Install test/dev deps (fast) or full requirements
pip install pytest ruff
# Or, for full runtime features (PyPDF2, pdfplumber, python-docx, Ollama client):
# pip install -r requirements.txt

# Run unit tests
pytest -q

# NOTE: Full summarization requires Ollama installed and a model pulled.
# See the 'Installation' section below for Ollama setup.
```

## Features

- 📄 **Supports PDF and DOCX files** - Works with scientific papers, books, reports, etc.
- 🤖 **Local AI Processing** - Uses Ollama with Gemma3:4b (runs locally, no data sent to cloud)
- ✂️ **Intelligent Chunking** - Automatically splits documents by sections, chapters, and paragraphs
- 📊 **Multiple Output Formats** - Markdown, JSON, or plain text
- 🎨 **Beautiful Console Output** - Rich formatting with progress indicators
- ⚙️ **Auto-Setup** - Automatically checks and offers to install Ollama and download the model

## Installation

### 1. Clone/Create the project

```bash
cd pdf_summarize
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Linux/Mac
# or
venv\Scripts\activate  # On Windows
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama (if not already installed)

The tool will prompt you to install Ollama if it's not detected, or you can install it manually:

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**macOS:**
```bash
brew install ollama
# or download from https://ollama.com/download
```

**Windows:**
Download from https://ollama.com/download

### 5. Start Ollama and pull the model

```bash
# Start the Ollama service (run in a separate terminal)
ollama serve

# Pull the Gemma3:4b model
ollama pull gemma3:4b
```

## Usage

### Basic Usage

```bash
# Summarize a PDF file (output to console)
python main.py document.pdf

# Summarize a DOCX file
python main.py report.docx
```

### Save to File

```bash
# Save as Markdown (default)
python main.py paper.pdf -o summary

# Save as JSON
python main.py paper.pdf -o summary -f json

# Save as plain text
python main.py paper.pdf -o summary -f text
```

### Advanced Options

```bash
# Use a different model
python main.py document.pdf -m llama3:8b

# Adjust chunk size (default: 2000 characters)
python main.py document.pdf -c 3000

# Skip Ollama checks (if you know it's running)
python main.py document.pdf --skip-check
```

### Command Line Options

| Option | Description |
|--------|-------------|
| `-o, --output` | Output file path (extension added automatically) |
| `-f, --format` | Output format: `markdown`, `json`, or `text` (default: markdown) |
| `-m, --model` | Ollama model to use (default: `gemma3:4b`) |
| `-c, --chunk-size` | Maximum characters per chunk (default: 2000) |
| `--skip-check` | Skip Ollama installation/status checks |

## Output Formats

### Markdown (default)
Creates a well-structured Markdown file with:
- Document metadata and statistics
- Table of contents
- Section-by-section summaries
- Word count comparisons

### JSON
Machine-readable format containing:
- All metadata
- Array of summaries with full details
- Useful for further processing

### Plain Text
Simple text format for:
- Easy reading in any environment
- Copy/paste into other documents

## Project Structure

```
pdf_summarize/
├── main.py                    # Main CLI application
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── src/
    ├── __init__.py
    ├── document_parser.py     # PDF/DOCX text extraction
    ├── text_chunker.py        # Intelligent text splitting
    ├── ollama_integration.py  # Ollama setup and API
    └── output_formatter.py    # Output formatting
```

## Supported Document Types

- **PDF files** (.pdf) - Scientific papers, books, reports
- **Word documents** (.docx) - Reports, articles, manuscripts

## Tips for Best Results

1. **Scientific Papers**: The chunker automatically detects common sections (Abstract, Introduction, Methods, Results, Discussion, Conclusion)

2. **Books**: Works best with well-structured documents that have clear chapter divisions

3. **Large Documents**: Adjust `--chunk-size` based on your needs:
   - Smaller chunks (1000-1500): More detailed summaries
   - Larger chunks (2500-4000): Broader summaries

4. **Model Selection**: 
   - `gemma3:4b` - Fast, good quality (default)
   - `gemma3:12b` - Better quality, slower
   - `llama3:8b` - Alternative option

## Requirements

- Python 3.10+
- Ollama installed and running
- ~3GB disk space for Gemma3:4b model
- 8GB+ RAM recommended

## License

MIT License - feel free to use and modify!

## Examples & Tests

- A sample generated summary is included at `examples/sample_summary.md` so reviewers can inspect output without running the model.
- Minimal unit tests are provided under `tests/` (run with `pytest`).
- A basic GitHub Actions workflow is included at `.github/workflows/ci.yml` to run tests on push/PR.
