"""Tests for PlasmateReader."""

import json
from unittest.mock import MagicMock, patch

import pytest

from llama_index_plasmate import PlasmateReader


class TestPlasmateReader:
    """Tests for PlasmateReader class."""

    def test_init_defaults(self):
        """Test default initialization."""
        reader = PlasmateReader()
        assert reader.api_key is None
        assert reader.api_base == "https://cache.plasmate.app"

    def test_init_custom(self):
        """Test custom initialization."""
        reader = PlasmateReader(
            api_key="test-key",
            api_base="https://custom.example.com/",
        )
        assert reader.api_key == "test-key"
        assert reader.api_base == "https://custom.example.com"

    def test_som_to_document_basic(self):
        """Test converting SOM data to Document."""
        reader = PlasmateReader()
        som_data = {
            "title": "Test Page",
            "version": "1.0",
            "compression_ratio": 10.5,
            "html_bytes": 10000,
            "som_bytes": 952,
            "regions": [
                {
                    "elements": [
                        {"type": "h1", "text": "Main Heading"},
                        {"type": "p", "text": "This is a paragraph."},
                    ]
                }
            ],
        }

        doc = reader._som_to_document("https://example.com", som_data)

        assert "Main Heading" in doc.text
        assert "This is a paragraph." in doc.text
        assert doc.metadata["source"] == "https://example.com"
        assert doc.metadata["title"] == "Test Page"
        assert doc.metadata["som_version"] == "1.0"
        assert doc.metadata["compression_ratio"] == 10.5
        assert doc.metadata["html_bytes"] == 10000
        assert doc.metadata["som_bytes"] == 952

    def test_extract_link_with_href(self):
        """Test extracting link with href context."""
        reader = PlasmateReader()
        element = {
            "type": "a",
            "text": "Click here",
            "href": "https://example.com/page",
        }

        text = reader._extract_element_text(element)
        assert text == "Click here (https://example.com/page)"

    def test_extract_unordered_list(self):
        """Test extracting unordered list."""
        reader = PlasmateReader()
        element = {
            "type": "ul",
            "items": [
                {"text": "Item 1"},
                {"text": "Item 2"},
                {"text": "Item 3"},
            ],
        }

        text = reader._extract_element_text(element)
        assert "- Item 1" in text
        assert "- Item 2" in text
        assert "- Item 3" in text

    def test_extract_ordered_list(self):
        """Test extracting ordered list."""
        reader = PlasmateReader()
        element = {
            "type": "ol",
            "items": [
                {"text": "First"},
                {"text": "Second"},
                {"text": "Third"},
            ],
        }

        text = reader._extract_element_text(element)
        assert "1. First" in text
        assert "2. Second" in text
        assert "3. Third" in text

    def test_extract_table(self):
        """Test extracting table."""
        reader = PlasmateReader()
        element = {
            "type": "table",
            "rows": [
                {"cells": [{"text": "Header 1"}, {"text": "Header 2"}]},
                {"cells": [{"text": "Cell 1"}, {"text": "Cell 2"}]},
            ],
        }

        text = reader._extract_element_text(element)
        assert "Header 1 | Header 2" in text
        assert "Cell 1 | Cell 2" in text

    def test_extract_nested_regions(self):
        """Test extracting from nested regions."""
        reader = PlasmateReader()
        som_data = {
            "title": "Test",
            "regions": [
                {
                    "elements": [{"type": "h1", "text": "Outer"}],
                    "regions": [
                        {
                            "elements": [{"type": "p", "text": "Inner paragraph"}],
                        }
                    ],
                }
            ],
        }

        doc = reader._som_to_document("https://example.com", som_data)
        assert "Outer" in doc.text
        assert "Inner paragraph" in doc.text

    @patch("llama_index_plasmate.som_reader.requests.post")
    def test_fetch_from_api_success(self, mock_post):
        """Test successful API fetch."""
        reader = PlasmateReader(api_key="test-key")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "title": "API Response",
            "version": "1.0",
            "regions": [],
        }
        mock_post.return_value = mock_response

        result = reader._fetch_from_api("https://example.com")

        assert result is not None
        assert result["title"] == "API Response"
        mock_post.assert_called_once()

    @patch("llama_index_plasmate.som_reader.requests.post")
    def test_fetch_from_api_failure(self, mock_post):
        """Test API fetch failure returns None."""
        reader = PlasmateReader()

        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_post.return_value = mock_response

        result = reader._fetch_from_api("https://example.com")
        assert result is None

    @patch("llama_index_plasmate.som_reader.subprocess.run")
    def test_fetch_from_cli_success(self, mock_run):
        """Test successful CLI fetch."""
        reader = PlasmateReader()

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = json.dumps({
            "title": "CLI Response",
            "version": "1.0",
            "regions": [],
        })
        mock_run.return_value = mock_result

        result = reader._fetch_from_cli("https://example.com")

        assert result is not None
        assert result["title"] == "CLI Response"

    @patch("llama_index_plasmate.som_reader.subprocess.run")
    def test_fetch_from_cli_not_found(self, mock_run):
        """Test CLI not found returns None."""
        reader = PlasmateReader()
        mock_run.side_effect = FileNotFoundError()

        result = reader._fetch_from_cli("https://example.com")
        assert result is None

    @patch.object(PlasmateReader, "_fetch_som")
    def test_load_data(self, mock_fetch):
        """Test load_data returns documents."""
        reader = PlasmateReader()

        mock_fetch.return_value = {
            "title": "Test Page",
            "version": "1.0",
            "compression_ratio": 5.0,
            "html_bytes": 5000,
            "som_bytes": 1000,
            "regions": [
                {"elements": [{"type": "p", "text": "Hello world"}]}
            ],
        }

        docs = reader.load_data(urls=["https://example.com"])

        assert len(docs) == 1
        assert "Hello world" in docs[0].text
        assert docs[0].metadata["source"] == "https://example.com"

    @patch.object(PlasmateReader, "_fetch_som")
    def test_load_data_skips_failed(self, mock_fetch):
        """Test load_data skips URLs that fail to fetch."""
        reader = PlasmateReader()
        mock_fetch.return_value = None

        docs = reader.load_data(urls=["https://example.com"])
        assert len(docs) == 0
