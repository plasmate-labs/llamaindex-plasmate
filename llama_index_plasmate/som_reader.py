"""Plasmate SOM Reader for LlamaIndex."""

import json
import subprocess
from typing import List, Optional

import requests
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document


class PlasmateReader(BaseReader):
    """Reader for Plasmate SOM (Structured Object Model).

    Converts web pages to clean, structured documents using the Plasmate
    SOM Cache API or local plasmate CLI fallback.

    Args:
        api_key: Optional API key for authenticated access.
        api_base: Base URL for the SOM Cache API.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: str = "https://cache.plasmate.app",
    ) -> None:
        """Initialize the Plasmate reader."""
        super().__init__()
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")

    def load_data(self, urls: List[str]) -> List[Document]:
        """Load documents from URLs using Plasmate SOM.

        Args:
            urls: List of URLs to fetch and convert.

        Returns:
            List of Document objects with extracted text and metadata.
        """
        documents = []

        for url in urls:
            som_data = self._fetch_som(url)
            if som_data:
                doc = self._som_to_document(url, som_data)
                documents.append(doc)

        return documents

    def _fetch_som(self, url: str) -> Optional[dict]:
        """Fetch SOM data for a URL, with CLI fallback.

        Args:
            url: The URL to fetch.

        Returns:
            SOM data dict or None if fetch failed.
        """
        # Try API first
        som_data = self._fetch_from_api(url)
        if som_data:
            return som_data

        # Fall back to CLI
        return self._fetch_from_cli(url)

    def _fetch_from_api(self, url: str) -> Optional[dict]:
        """Fetch SOM from the cache API.

        Args:
            url: The URL to fetch.

        Returns:
            SOM data dict or None if API call failed.
        """
        try:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            response = requests.post(
                f"{self.api_base}/v1/som",
                headers=headers,
                json={"url": url},
                timeout=30,
            )

            if response.status_code == 200:
                return response.json()

        except requests.RequestException:
            pass

        return None

    def _fetch_from_cli(self, url: str) -> Optional[dict]:
        """Fetch SOM using local plasmate CLI.

        Args:
            url: The URL to fetch.

        Returns:
            SOM data dict or None if CLI call failed.
        """
        try:
            result = subprocess.run(
                ["plasmate", "som", url, "--json"],
                capture_output=True,
                text=True,
                timeout=60,
            )

            if result.returncode == 0:
                return json.loads(result.stdout)

        except (subprocess.SubprocessError, json.JSONDecodeError, FileNotFoundError):
            pass

        return None

    def _som_to_document(self, url: str, som_data: dict) -> Document:
        """Convert SOM data to a LlamaIndex Document.

        Args:
            url: Source URL.
            som_data: Parsed SOM data.

        Returns:
            Document with extracted text and metadata.
        """
        # Extract text content
        text_parts = []
        self._extract_text(som_data.get("regions", []), text_parts)

        text = "\n\n".join(text_parts)

        # Build metadata
        metadata = {
            "source": url,
            "title": som_data.get("title", ""),
            "som_version": som_data.get("version", ""),
            "compression_ratio": som_data.get("compression_ratio", 0),
            "html_bytes": som_data.get("html_bytes", 0),
            "som_bytes": som_data.get("som_bytes", 0),
        }

        return Document(text=text, metadata=metadata)

    def _extract_text(self, regions: List[dict], text_parts: List[str]) -> None:
        """Recursively extract text from SOM regions.

        Args:
            regions: List of SOM region dicts.
            text_parts: Accumulator for extracted text parts.
        """
        for region in regions:
            # Process elements in this region
            elements = region.get("elements", [])
            for element in elements:
                text = self._extract_element_text(element)
                if text:
                    text_parts.append(text)

            # Process nested regions
            nested = region.get("regions", [])
            if nested:
                self._extract_text(nested, text_parts)

    def _extract_element_text(self, element: dict) -> Optional[str]:
        """Extract text from a single SOM element.

        Args:
            element: SOM element dict.

        Returns:
            Extracted text or None.
        """
        element_type = element.get("type", "")
        text = element.get("text", "")

        if element_type in ("h1", "h2", "h3", "h4", "h5", "h6"):
            # Headings
            return text

        elif element_type == "p":
            # Paragraphs
            return text

        elif element_type == "a":
            # Links with context
            href = element.get("href", "")
            if href and text:
                return f"{text} ({href})"
            return text

        elif element_type in ("ul", "ol"):
            # Lists
            items = element.get("items", [])
            if items:
                prefix = "- " if element_type == "ul" else ""
                lines = []
                for i, item in enumerate(items):
                    item_text = item.get("text", "") if isinstance(item, dict) else str(item)
                    if element_type == "ol":
                        lines.append(f"{i + 1}. {item_text}")
                    else:
                        lines.append(f"{prefix}{item_text}")
                return "\n".join(lines)

        elif element_type == "table":
            # Tables
            return self._extract_table_text(element)

        elif element_type == "text":
            # Plain text nodes
            return text

        return None

    def _extract_table_text(self, table: dict) -> Optional[str]:
        """Extract text from a table element.

        Args:
            table: SOM table element dict.

        Returns:
            Formatted table text or None.
        """
        rows = table.get("rows", [])
        if not rows:
            return None

        lines = []
        for row in rows:
            cells = row.get("cells", [])
            cell_texts = []
            for cell in cells:
                cell_text = cell.get("text", "") if isinstance(cell, dict) else str(cell)
                cell_texts.append(cell_text)
            if cell_texts:
                lines.append(" | ".join(cell_texts))

        return "\n".join(lines) if lines else None
