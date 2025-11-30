"""
Ollama Integration Module
Handles Ollama installation check, model management, and text summarization.
"""

import subprocess
import shutil
import sys
import platform
from typing import Optional

try:
    import ollama
    OLLAMA_PYTHON_AVAILABLE = True
except ImportError:
    OLLAMA_PYTHON_AVAILABLE = False


class OllamaManager:
    """Manage Ollama installation and model operations."""

    DEFAULT_MODEL = "gemma3:4b"

    def __init__(self, model: str = DEFAULT_MODEL):
        """
        Initialize the Ollama manager.

        Args:
            model: The Ollama model to use for summarization
        """
        self.model = model

    def is_ollama_installed(self) -> bool:
        """Check if Ollama CLI is installed."""
        return shutil.which("ollama") is not None

    def is_ollama_running(self) -> bool:
        """Check if Ollama service is running."""
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=10
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def get_installation_instructions(self) -> str:
        """Get platform-specific installation instructions for Ollama."""
        system = platform.system().lower()

        if system == "linux":
            return (
                "To install Ollama on Linux, run:\n"
                "  curl -fsSL https://ollama.com/install.sh | sh\n\n"
                "Then start the service with:\n"
                "  ollama serve"
            )
        elif system == "darwin":
            return (
                "To install Ollama on macOS:\n"
                "  1. Download from https://ollama.com/download\n"
                "  2. Or use Homebrew: brew install ollama\n\n"
                "Then start the service with:\n"
                "  ollama serve"
            )
        elif system == "windows":
            return (
                "To install Ollama on Windows:\n"
                "  1. Download from https://ollama.com/download\n"
                "  2. Run the installer\n\n"
                "Ollama will start automatically after installation."
            )
        else:
            return (
                "Please visit https://ollama.com/download for installation instructions."
            )

    def install_ollama(self) -> bool:
        """
        Attempt to install Ollama automatically (Linux only).

        Returns:
            True if installation was successful, False otherwise
        """
        if platform.system().lower() != "linux":
            print("Automatic installation is only supported on Linux.")
            print(self.get_installation_instructions())
            return False

        print("Installing Ollama...")
        try:
            # Download and run the install script
            result = subprocess.run(
                ["bash", "-c", "curl -fsSL https://ollama.com/install.sh | sh"],
                capture_output=True,
                text=True,
                timeout=300  # 5 minute timeout
            )

            if result.returncode == 0:
                print("Ollama installed successfully!")
                return True
            else:
                print(f"Installation failed: {result.stderr}")
                return False

        except subprocess.TimeoutExpired:
            print("Installation timed out.")
            return False
        except Exception as e:
            print(f"Installation error: {e}")
            return False

    def is_model_available(self) -> bool:
        """Check if the specified model is available locally."""
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=10
            )
            return self.model in result.stdout
        except Exception:
            return False

    def pull_model(self) -> bool:
        """
        Pull/download the specified model.

        Returns:
            True if successful, False otherwise
        """
        print(f"Pulling model {self.model}... This may take a while.")
        try:
            result = subprocess.run(
                ["ollama", "pull", self.model],
                capture_output=False,  # Show progress to user
                timeout=1800  # 30 minute timeout for large models
            )
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            print("Model download timed out.")
            return False
        except Exception as e:
            print(f"Error pulling model: {e}")
            return False

    def ensure_ready(self) -> bool:
        """
        Ensure Ollama is installed, running, and the model is available.

        Returns:
            True if everything is ready, False otherwise
        """
        # Check if Ollama is installed
        if not self.is_ollama_installed():
            print("Ollama is not installed.")
            user_input = input("Would you like to install it now? (y/n): ").strip().lower()

            if user_input == 'y':
                if not self.install_ollama():
                    print(self.get_installation_instructions())
                    return False
            else:
                print(self.get_installation_instructions())
                return False

        # Check if Ollama is running
        if not self.is_ollama_running():
            print("Ollama service is not running.")
            print("Please start it with: ollama serve")
            print("Or run 'ollama serve' in a separate terminal.")

            # Try to start it automatically on Linux
            if platform.system().lower() == "linux":
                user_input = input("Would you like to try starting it automatically? (y/n): ").strip().lower()
                if user_input == 'y':
                    try:
                        subprocess.Popen(
                            ["ollama", "serve"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL
                        )
                        import time
                        print("Waiting for Ollama to start...")
                        time.sleep(5)

                        if not self.is_ollama_running():
                            print("Failed to start Ollama automatically.")
                            return False
                        print("Ollama started successfully!")
                    except Exception as e:
                        print(f"Failed to start Ollama: {e}")
                        return False
                else:
                    return False

        # Check if model is available
        if not self.is_model_available():
            print(f"Model {self.model} is not available locally.")
            user_input = input(f"Would you like to download {self.model}? (y/n): ").strip().lower()

            if user_input == 'y':
                if not self.pull_model():
                    return False
                print(f"Model {self.model} downloaded successfully!")
            else:
                return False

        return True

    def summarize(
        self, 
        text: str, 
        context: str = "",
        section_title: str = "",
        summary_type: str = "detailed"
    ) -> str:
        """
        Summarize the given text using Ollama.

        Args:
            text: The text to summarize
            context: Additional context about the document
            section_title: Title of the section being summarized
            summary_type: Type of summary - "detailed", "brief", or "key_points"

        Returns:
            Summarized text
        """
        if not OLLAMA_PYTHON_AVAILABLE:
            return self._summarize_cli(text, context, section_title, summary_type)

        return self._summarize_python(text, context, section_title, summary_type)

    def _summarize_python(
        self, 
        text: str, 
        context: str = "",
        section_title: str = "",
        summary_type: str = "detailed"
    ) -> str:
        """Summarize using the Ollama Python library."""
        prompt = self._build_prompt(text, context, section_title, summary_type)

        try:
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={
                    "temperature": 0.2,  # Lower temperature for faithful summaries
                    "top_p": 0.9,
                    "num_predict": 1024,  # Allow longer responses for detailed summaries
                }
            )
            return response["response"].strip()
        except Exception as e:
            raise RuntimeError(f"Summarization failed: {e}")

    def _summarize_cli(
        self, 
        text: str, 
        context: str = "",
        section_title: str = "",
        summary_type: str = "detailed"
    ) -> str:
        """Summarize using the Ollama CLI (fallback)."""
        prompt = self._build_prompt(text, context, section_title, summary_type)

        try:
            result = subprocess.run(
                ["ollama", "run", self.model],
                input=prompt,
                capture_output=True,
                text=True,
                timeout=180  # Increased timeout for detailed summaries
            )

            if result.returncode != 0:
                raise RuntimeError(f"Ollama CLI error: {result.stderr}")

            return result.stdout.strip()
        except subprocess.TimeoutExpired:
            raise RuntimeError("Summarization timed out")
        except Exception as e:
            raise RuntimeError(f"Summarization failed: {e}")

    def _build_prompt(
        self, 
        text: str, 
        context: str = "",
        section_title: str = "",
        summary_type: str = "detailed"
    ) -> str:
        """
        Build an optimized summarization prompt that preserves substance.
        
        The prompt is designed to:
        - Preserve ALL key arguments, evidence, and conclusions
        - Maintain the logical flow and reasoning
        - Keep important names, dates, figures, and citations
        - Condense language without losing meaning
        """
        section_str = f"\nSection: {section_title}" if section_title else ""
        context_str = f"\nDocument Context: {context}" if context else ""
        
        if summary_type == "key_points":
            return self._build_key_points_prompt(text, section_str, context_str)
        elif summary_type == "brief":
            return self._build_brief_prompt(text, section_str, context_str)
        else:
            return self._build_detailed_prompt(text, section_str, context_str)
    
    def _build_detailed_prompt(self, text: str, section_str: str, context_str: str) -> str:
        """Build prompt for detailed, substance-preserving summary."""
        return f"""You are an expert academic summarizer. Your task is to create a CONCENTRATED version of the following text that preserves ALL substantive content while reducing length.
{section_str}{context_str}

CRITICAL REQUIREMENTS:
1. PRESERVE ALL KEY CONTENT:
   - Every main argument and its supporting evidence
   - All conclusions and findings
   - Important names, dates, statistics, and citations
   - Cause-and-effect relationships
   - Definitions of key concepts

2. MAINTAIN LOGICAL STRUCTURE:
   - Keep the flow of reasoning intact
   - Preserve transitions between ideas
   - Maintain the author's line of argument

3. CONDENSE BY:
   - Removing redundant phrases and filler words
   - Combining related sentences
   - Using more precise vocabulary
   - Eliminating unnecessary examples (keep the best one)
   - Removing verbose expressions

4. DO NOT:
   - Skip important details or arguments
   - Add your own interpretations
   - Change the meaning or emphasis
   - Use phrases like "The text discusses..." or "The author mentions..."

TEXT TO SUMMARIZE:
---
{text}
---

Provide a concentrated summary that a reader could use INSTEAD of reading the original without missing any important information:"""

    def _build_brief_prompt(self, text: str, section_str: str, context_str: str) -> str:
        """Build prompt for brief summary."""
        return f"""Summarize the following text in 2-3 sentences, capturing only the most essential point(s).
{section_str}{context_str}

TEXT:
---
{text}
---

Brief summary:"""

    def _build_key_points_prompt(self, text: str, section_str: str, context_str: str) -> str:
        """Build prompt for key points extraction."""
        return f"""Extract the key points from the following text as a bullet-point list.
{section_str}{context_str}

Requirements:
- Include ALL significant points, arguments, and findings
- Preserve specific facts, figures, and evidence
- Use complete, clear sentences for each point
- Maintain logical order

TEXT:
---
{text}
---

Key Points:"""

    def summarize_for_book(self, text: str, chapter_title: str = "") -> str:
        """
        Specialized summarization for book chapters.
        Optimized for narrative and argumentative content.
        """
        prompt = f"""You are summarizing a chapter from a book. Create a concentrated version that captures the full substance.
{f"Chapter: {chapter_title}" if chapter_title else ""}

Your summary must:
1. Preserve the chapter's main thesis and all supporting arguments
2. Keep important quotes, examples, and evidence
3. Maintain the narrative flow and logical progression
4. Include key terms and their definitions
5. Preserve any conclusions or implications

Reduce length by:
- Removing repetitive explanations
- Condensing verbose passages
- Combining related points
- Using precise language

CHAPTER TEXT:
---
{text}
---

Concentrated chapter summary:"""
        
        if OLLAMA_PYTHON_AVAILABLE:
            try:
                response = ollama.generate(
                    model=self.model,
                    prompt=prompt,
                    options={"temperature": 0.2, "top_p": 0.9, "num_predict": 1500}
                )
                return response["response"].strip()
            except Exception as e:
                raise RuntimeError(f"Summarization failed: {e}")
        else:
            return self._summarize_cli(text, "", chapter_title, "detailed")

    def summarize_scientific(self, text: str, section_type: str = "") -> str:
        """
        Specialized summarization for scientific papers.
        Preserves methodology, results, and statistical details.
        """
        section_guidance = {
            "abstract": "Preserve the research question, methodology, key findings, and conclusions.",
            "introduction": "Keep the problem statement, research gaps, hypotheses, and study objectives.",
            "methods": "Preserve all methodological details: participants, procedures, measures, and analysis approach.",
            "results": "Keep ALL statistical findings, effect sizes, confidence intervals, and p-values.",
            "discussion": "Preserve interpretations, limitations, implications, and future directions.",
        }
        
        guidance = section_guidance.get(
            section_type.lower(), 
            "Preserve all scientific details, findings, and reasoning."
        )
        
        prompt = f"""You are summarizing a section from a scientific paper. Preserve all substantive scientific content.
{f"Section Type: {section_type}" if section_type else ""}

CRITICAL: {guidance}

Scientific content to ALWAYS preserve:
- Hypotheses and research questions
- Sample sizes and participant characteristics
- Statistical values (p-values, effect sizes, CIs)
- Specific findings and measurements
- Limitations and caveats
- Citations to other works

TEXT:
---
{text}
---

Scientific summary:"""
        
        if OLLAMA_PYTHON_AVAILABLE:
            try:
                response = ollama.generate(
                    model=self.model,
                    prompt=prompt,
                    options={"temperature": 0.15, "top_p": 0.85, "num_predict": 1200}
                )
                return response["response"].strip()
            except Exception as e:
                raise RuntimeError(f"Summarization failed: {e}")
        else:
            return self._summarize_cli(text, "", section_type, "detailed")


def check_ollama_setup(model: str = "gemma3:4b") -> bool:
    """
    Convenience function to check and setup Ollama.

    Args:
        model: The model to use

    Returns:
        True if setup is complete and ready
    """
    manager = OllamaManager(model)
    return manager.ensure_ready()
