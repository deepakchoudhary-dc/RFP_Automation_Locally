import unittest
from unittest.mock import MagicMock, patch
import os
import json

from setup import check_ollama_running
from parser import clean_and_parse_json
from generator import RFPResponseEngine
from main import ensure_directory_structure

class TestRFPSystem(unittest.TestCase):
    def test_clean_and_parse_json_valid(self):
        raw = '[{"id": "1.1", "question": "What is the SLA?", "type": "technical"}]'
        res = clean_and_parse_json(raw)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["id"], "1.1")
        self.assertEqual(res[0]["question"], "What is the SLA?")

    def test_clean_and_parse_json_markdown_wrapped(self):
        raw = '```json\n[{"id": "2.1", "question": "Security policy?", "type": "security"}]\n```'
        res = clean_and_parse_json(raw)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["id"], "2.1")

    def test_clean_and_parse_json_object_wrapped(self):
        raw = '{"questions": [{"id": "3", "question": "Commercial pricing?", "type": "commercial"}]}'
        res = clean_and_parse_json(raw)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["id"], "3")

    @patch('requests.get')
    def test_check_ollama_running(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        self.assertTrue(check_ollama_running())

        import requests
        mock_get.side_effect = requests.exceptions.ConnectionError("Connection refused")
        self.assertFalse(check_ollama_running())

    @patch('ollama.chat')
    def test_rfp_response_engine_confidence_flagging(self, mock_chat):
        # Setup mock return value for Ollama
        mock_chat.return_value = {
            'message': {'content': 'Information not found in knowledge base'}
        }
        
        # Mock LocalKnowledgeBase
        mock_kb = MagicMock()
        mock_db = MagicMock()
        # Mock similarity search return
        mock_db.similarity_search.return_value = []
        mock_kb.get_vector_store.return_value = mock_db

        engine = RFPResponseEngine(knowledge_base=mock_kb, model_name="dummy")
        res = engine.generate_response("How does the system scale?")
        
        self.assertTrue(res["low_confidence"])
        self.assertIn("Information not found", res["answer"])

    @patch('ollama.chat')
    def test_rfp_response_engine_high_confidence(self, mock_chat):
        mock_chat.return_value = {
            'message': {'content': 'The system scales horizontally. [Source: scale.pdf]'}
        }
        
        mock_kb = MagicMock()
        mock_db = MagicMock()
        # Mock similarity search return with a mock document
        mock_doc = MagicMock()
        mock_doc.page_content = "The system scales horizontally."
        mock_doc.metadata = {'source_file': 'scale.pdf'}
        mock_db.similarity_search.return_value = [mock_doc]
        mock_kb.get_vector_store.return_value = mock_db

        engine = RFPResponseEngine(knowledge_base=mock_kb, model_name="dummy")
        res = engine.generate_response("How does the system scale?")
        
        self.assertFalse(res["low_confidence"])
        self.assertEqual(res["answer"], 'The system scales horizontally. [Source: scale.pdf]')
        self.assertEqual(res["citations"], ['scale.pdf'])

if __name__ == '__main__':
    unittest.main()
