"""
Text Chunker Module - Improved Version
Intelligent splitting of documents into semantically meaningful sections.
Preserves paragraph integrity and document structure.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from enum import Enum


class ChunkType(Enum):
    """Types of content chunks."""
    CHAPTER = "chapter"
    SECTION = "section"
    SUBSECTION = "subsection"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    QUOTE = "quote"


@dataclass
class TextChunk:
    """Represents a semantically meaningful chunk of text."""
    content: str
    chunk_number: int
    total_chunks: int
    chunk_type: ChunkType = ChunkType.PARAGRAPH
    title: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    parent_section: Optional[str] = None
    word_count: int = 0
    
    def __post_init__(self):
        self.word_count = len(self.content.split())


@dataclass
class DocumentStructure:
    """Represents the hierarchical structure of a document."""
    title: Optional[str] = None
    chapters: List[dict] = field(default_factory=list)
    sections: List[dict] = field(default_factory=list)
    

class SemanticTextChunker:
    """
    Intelligent text chunker that preserves document structure and meaning.
    
    Key features:
    - Detects and preserves paragraph boundaries
    - Identifies section/chapter headers
    - Keeps related content together
    - Respects semantic boundaries (don't split mid-argument)
    """
    
    # Patterns for detecting structural elements
    CHAPTER_PATTERNS = [
        r'^(?:CHAPTER|Chapter)\s+(\d+|[IVXLC]+)[\s:.\-]*(.*)$',
        r'^(\d+)\.\s+([A-Z][A-Za-z\s]+)$',  # "1. Introduction"
        r'^(PART|Part)\s+(\d+|[IVXLC]+)[\s:.\-]*(.*)$',
    ]
    
    SECTION_PATTERNS = [
        r'^(\d+\.\d+)\s+(.+)$',  # "1.1 Background"
        r'^([A-Z][A-Z\s]{2,50})$',  # ALL CAPS HEADERS
        r'^(Abstract|Introduction|Conclusion|Summary|References|Bibliography|'
        r'Methods|Results|Discussion|Background|Literature Review|'
        r'Methodology|Findings|Analysis|Acknowledgements?)[\s:]*$',
    ]
    
    SUBSECTION_PATTERNS = [
        r'^(\d+\.\d+\.\d+)\s+(.+)$',  # "1.1.1 Details"
        r'^([a-z])\)\s+(.+)$',  # "a) First point"
        r'^([ivx]+)\)\s+(.+)$',  # "i) Roman numeral"
    ]
    
    # Paragraph boundary indicators
    PARAGRAPH_BREAK_INDICATORS = [
        r'\n\s*\n',  # Double newline
        r'\n\t',     # Newline followed by tab (indentation)
    ]
    
    def __init__(
        self,
        target_chunk_size: int = 1500,
        min_chunk_size: int = 300,
        max_chunk_size: int = 3000,
        preserve_paragraphs: bool = True,
        overlap_sentences: int = 1
    ):
        """
        Initialize the semantic text chunker.
        
        Args:
            target_chunk_size: Ideal chunk size in characters
            min_chunk_size: Minimum chunk size (avoid tiny chunks)
            max_chunk_size: Maximum chunk size (will split if exceeded)
            preserve_paragraphs: Never split mid-paragraph if possible
            overlap_sentences: Number of sentences to overlap between chunks for context
        """
        self.target_chunk_size = target_chunk_size
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.preserve_paragraphs = preserve_paragraphs
        self.overlap_sentences = overlap_sentences
        
        # Compile patterns
        self._chapter_re = [re.compile(p, re.MULTILINE) for p in self.CHAPTER_PATTERNS]
        self._section_re = [re.compile(p, re.MULTILINE | re.IGNORECASE) for p in self.SECTION_PATTERNS]
        self._subsection_re = [re.compile(p, re.MULTILINE) for p in self.SUBSECTION_PATTERNS]
    
    def chunk_document(self, text: str, metadata: Optional[dict] = None) -> List[TextChunk]:
        """
        Chunk a document into semantically meaningful pieces.
        
        Args:
            text: The full document text
            metadata: Optional document metadata (page info, etc.)
            
        Returns:
            List of TextChunk objects
        """
        if not text or not text.strip():
            return []
        
        # Step 1: Clean and normalize the text
        text = self._clean_text(text)
        
        # Step 2: Detect document structure
        structure = self._detect_structure(text)
        
        # Step 3: Split into semantic units (paragraphs within sections)
        semantic_units = self._extract_semantic_units(text, structure)
        
        # Step 4: Group units into optimal chunks
        chunks = self._create_chunks(semantic_units)
        
        # Step 5: Add overlap for context continuity
        if self.overlap_sentences > 0:
            chunks = self._add_context_overlap(chunks)
        
        # Create final TextChunk objects
        total = len(chunks)
        result = []
        for i, (content, title, chunk_type, parent) in enumerate(chunks):
            result.append(TextChunk(
                content=content.strip(),
                chunk_number=i + 1,
                total_chunks=total,
                chunk_type=chunk_type,
                title=title,
                parent_section=parent
            ))
        
        return result
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text while preserving structure."""
        # Remove page markers but track them
        text = re.sub(r'\[Page\s+\d+\]', '\n', text)
        
        # Normalize whitespace but preserve paragraph breaks
        # Replace multiple spaces with single space
        text = re.sub(r'[ \t]+', ' ', text)
        
        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # Preserve paragraph breaks (2+ newlines) but normalize them
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove hyphenation at line breaks (common in PDFs)
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
        
        # Fix broken sentences across lines (single newlines within paragraphs)
        # But be careful not to join headers
        lines = text.split('\n')
        fixed_lines = []
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                fixed_lines.append('')
                continue
                
            # Check if this line should be joined with the previous
            if (fixed_lines and 
                fixed_lines[-1] and 
                not fixed_lines[-1].endswith(('.', '!', '?', ':', '"', "'")) and
                not self._is_header(line) and
                not self._is_header(fixed_lines[-1]) and
                len(line) > 20):  # Avoid joining short lines that might be headers
                fixed_lines[-1] = fixed_lines[-1] + ' ' + line
            else:
                fixed_lines.append(line)
        
        return '\n'.join(fixed_lines)
    
    def _is_header(self, line: str) -> bool:
        """Check if a line is likely a header."""
        line = line.strip()
        if not line:
            return False
        
        # Check against patterns
        for pattern in self._chapter_re + self._section_re + self._subsection_re:
            if pattern.match(line):
                return True
        
        # Heuristics for headers
        # Short, title-cased, no ending punctuation
        if (len(line) < 100 and 
            not line.endswith(('.', ',', ';')) and
            (line.isupper() or line.istitle() or line[0].isupper())):
            words = line.split()
            if 1 <= len(words) <= 10:
                return True
        
        return False
    
    def _detect_structure(self, text: str) -> DocumentStructure:
        """Detect the hierarchical structure of the document."""
        structure = DocumentStructure()
        
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Check for chapters
            for pattern in self._chapter_re:
                match = pattern.match(line)
                if match:
                    structure.chapters.append({
                        'title': line,
                        'line_number': i,
                        'groups': match.groups()
                    })
                    break
            
            # Check for sections
            for pattern in self._section_re:
                match = pattern.match(line)
                if match:
                    structure.sections.append({
                        'title': line,
                        'line_number': i,
                        'groups': match.groups()
                    })
                    break
        
        return structure
    
    def _extract_semantic_units(
        self, 
        text: str, 
        structure: DocumentStructure
    ) -> List[Tuple[str, Optional[str], ChunkType, Optional[str]]]:
        """
        Extract semantic units (paragraphs) with their context.
        
        Returns list of tuples: (content, title, type, parent_section)
        """
        units = []
        
        # Split by paragraph breaks
        paragraphs = re.split(r'\n\s*\n', text)
        
        current_section = None
        current_chapter = None
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # Check if this is a header
            if self._is_header(para):
                # Determine header type
                is_chapter = any(p.match(para) for p in self._chapter_re)
                is_section = any(p.match(para) for p in self._section_re)
                
                if is_chapter:
                    current_chapter = para
                    current_section = para
                    # Don't create a separate chunk for just the header
                    continue
                elif is_section:
                    current_section = para
                    continue
            
            # This is a content paragraph
            chunk_type = ChunkType.PARAGRAPH
            
            # Detect special content types
            if self._is_list(para):
                chunk_type = ChunkType.LIST
            elif self._is_quote(para):
                chunk_type = ChunkType.QUOTE
            
            units.append((para, current_section, chunk_type, current_chapter))
        
        return units
    
    def _is_list(self, text: str) -> bool:
        """Check if text is a list."""
        lines = text.split('\n')
        list_indicators = 0
        for line in lines:
            line = line.strip()
            if re.match(r'^[\-\•\*\›\‣]\s', line):  # Bullet points
                list_indicators += 1
            elif re.match(r'^\d+[\.\)]\s', line):  # Numbered list
                list_indicators += 1
            elif re.match(r'^[a-z][\.\)]\s', line):  # Letter list
                list_indicators += 1
        return list_indicators >= 2
    
    def _is_quote(self, text: str) -> bool:
        """Check if text is a quote."""
        text = text.strip()
        return (text.startswith('"') and text.endswith('"')) or \
               (text.startswith('"') and text.endswith('"')) or \
               (text.startswith('«') and text.endswith('»'))
    
    def _create_chunks(
        self, 
        units: List[Tuple[str, Optional[str], ChunkType, Optional[str]]]
    ) -> List[Tuple[str, Optional[str], ChunkType, Optional[str]]]:
        """
        Group semantic units into appropriately sized chunks.
        Respects paragraph boundaries and section groupings.
        """
        if not units:
            return []
        
        chunks = []
        current_chunk_content = []
        current_chunk_size = 0
        current_section = units[0][1]
        current_parent = units[0][3]
        
        for content, section, chunk_type, parent in units:
            content_size = len(content)
            
            # Check if we should start a new chunk
            should_split = False
            
            # New section always starts a new chunk (if current has content)
            if section != current_section and current_chunk_content:
                should_split = True
            
            # Exceeding max size
            elif current_chunk_size + content_size > self.max_chunk_size and current_chunk_content:
                should_split = True
            
            # Reached target size and this is a good breaking point
            elif (current_chunk_size >= self.target_chunk_size and 
                  current_chunk_content and
                  content_size > self.min_chunk_size):
                should_split = True
            
            if should_split:
                # Save current chunk
                combined = '\n\n'.join(current_chunk_content)
                chunks.append((combined, current_section, ChunkType.SECTION, current_parent))
                
                # Start new chunk
                current_chunk_content = [content]
                current_chunk_size = content_size
                current_section = section
                current_parent = parent
            else:
                # Add to current chunk
                current_chunk_content.append(content)
                current_chunk_size += content_size
                if section:
                    current_section = section
                if parent:
                    current_parent = parent
        
        # Don't forget the last chunk
        if current_chunk_content:
            combined = '\n\n'.join(current_chunk_content)
            chunks.append((combined, current_section, ChunkType.SECTION, current_parent))
        
        # Handle chunks that are too large by splitting them
        final_chunks = []
        for content, section, chunk_type, parent in chunks:
            if len(content) > self.max_chunk_size:
                # Split large chunk by sentences
                sub_chunks = self._split_by_sentences(content)
                for sub in sub_chunks:
                    final_chunks.append((sub, section, chunk_type, parent))
            else:
                final_chunks.append((content, section, chunk_type, parent))
        
        return final_chunks
    
    def _split_by_sentences(self, text: str) -> List[str]:
        """Split text by sentences when paragraphs are too large."""
        # Sentence splitting pattern (handles common abbreviations)
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(sentence_pattern, text)
        
        chunks = []
        current = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            if current_size + sentence_size > self.target_chunk_size and current:
                chunks.append(' '.join(current))
                current = [sentence]
                current_size = sentence_size
            else:
                current.append(sentence)
                current_size += sentence_size
        
        if current:
            chunks.append(' '.join(current))
        
        return chunks
    
    def _add_context_overlap(
        self, 
        chunks: List[Tuple[str, Optional[str], ChunkType, Optional[str]]]
    ) -> List[Tuple[str, Optional[str], ChunkType, Optional[str]]]:
        """Add sentence overlap between chunks for context continuity."""
        if len(chunks) <= 1 or self.overlap_sentences <= 0:
            return chunks
        
        result = []
        
        for i, (content, section, chunk_type, parent) in enumerate(chunks):
            if i == 0:
                result.append((content, section, chunk_type, parent))
                continue
            
            # Get last sentences from previous chunk
            prev_content = chunks[i-1][0]
            prev_sentences = self._get_last_sentences(prev_content, self.overlap_sentences)
            
            if prev_sentences:
                # Add context marker
                new_content = f"[...] {prev_sentences}\n\n{content}"
            else:
                new_content = content
            
            result.append((new_content, section, chunk_type, parent))
        
        return result
    
    def _get_last_sentences(self, text: str, n: int) -> str:
        """Get the last n sentences from text."""
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(sentence_pattern, text)
        
        if len(sentences) <= n:
            return ''
        
        return ' '.join(sentences[-n:])


def chunk_document(text: str, target_size: int = 1500) -> List[TextChunk]:
    """
    Convenience function to chunk a document.
    
    Args:
        text: The document text
        target_size: Target chunk size in characters
        
    Returns:
        List of TextChunk objects
    """
    chunker = SemanticTextChunker(target_chunk_size=target_size)
    return chunker.chunk_document(text)
