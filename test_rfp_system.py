import unittest
from unittest.mock import MagicMock, patch
import os
import json

from setup import check_ollama_running
from parser import clean_and_parse_json
from generator import RFPResponseEngine, HybridRetriever, LocalReRanker
from langchain_core.documents import Document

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

    @patch('generator.HybridRetriever')
    @patch('generator.LocalReRanker')
    @patch('ollama.chat')
    def test_rfp_response_engine_confidence_flagging(self, mock_chat, mock_reranker_class, mock_retriever_class):
        # Setup mocks
        mock_chat.return_value = {
            'message': {'content': 'Information not found in knowledge base'}
        }
        
        mock_kb = MagicMock()
        engine = RFPResponseEngine(knowledge_base=mock_kb, model_name="dummy")
        
        # Override the sub-components manually on mock engine
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = []
        engine.hybrid_retriever = mock_retriever
        
        mock_reranker = MagicMock()
        mock_reranker.rank.return_value = []
        engine.reranker = mock_reranker

        res = engine.generate_response("How does the system scale?")
        self.assertTrue(res["low_confidence"])
        self.assertIn("Information not found", res["answer"])

    @patch('generator.HybridRetriever')
    @patch('generator.LocalReRanker')
    @patch('ollama.chat')
    def test_rfp_response_engine_high_confidence(self, mock_chat, mock_reranker_class, mock_retriever_class):
        mock_chat.return_value = {
            'message': {'content': 'The system scales horizontally. [Source: scale.pdf]'}
        }
        
        mock_kb = MagicMock()
        engine = RFPResponseEngine(knowledge_base=mock_kb, model_name="dummy")
        
        mock_doc = Document(page_content="The system scales horizontally.", metadata={'source_file': 'scale.pdf'})
        
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [mock_doc]
        engine.hybrid_retriever = mock_retriever
        
        mock_reranker = MagicMock()
        mock_reranker.rank.return_value = [mock_doc]
        engine.reranker = mock_reranker

        res = engine.generate_response("How does the system scale?")
        self.assertFalse(res["low_confidence"])
        self.assertEqual(res["answer"], 'The system scales horizontally. [Source: scale.pdf]')
        self.assertEqual(res["citations"], ['scale.pdf'])

    def test_rrf_and_bm25_merging(self):
        """Test BM25 index initialization and merging logic in HybridRetriever."""
        mock_kb = MagicMock()
        doc1 = Document(page_content="This is the standard SLA agreement for server networks.", metadata={"chunk_id": "doc1", "source_file": "doc1.txt"})
        doc2 = Document(page_content="We encrypt data using AES-256 standards.", metadata={"chunk_id": "doc2", "source_file": "doc2.txt"})
        mock_kb.get_all_documents.return_value = [doc1, doc2]
        
        # Vector store similarity mock
        mock_db = MagicMock()
        mock_db.similarity_search.return_value = [doc1]
        mock_kb.get_vector_store.return_value = mock_db
        
        retriever = HybridRetriever(mock_kb)
        
        # Test retrieval of keyword specific documents
        results = retriever.retrieve("AES-256 encrypt")
        
        # The hybrid merger should find doc2 (via BM25) and doc1 (via vector db fallback)
        self.assertTrue(len(results) > 0)
        retrieved_ids = [d.metadata.get("chunk_id") for d in results]
        self.assertIn("doc2", retrieved_ids)

    def test_reranker_fallback_behavior(self):
        """Test that the LocalReRanker falls back gracefully if model loading fails."""
        reranker = LocalReRanker()
        # Force disable it as if weights failed to download
        reranker.enabled = False
        
        doc1 = Document(page_content="Block A")
        doc2 = Document(page_content="Block B")
        
        # Calling rank should return the documents in original order without crashing
        results = reranker.rank("query text", [doc1, doc2])
        self.assertEqual(results, [doc1, doc2])

if __name__ == '__main__':
    unittest.main()
