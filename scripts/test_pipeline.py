import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# Ensure the parent directory is in python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import settings
from src.ingestion.parser import clean_text, extract_article_number, chunk_text
from src.retrieval.router import route_query
from src.llm.grammar import parse_and_validate_json, RegulationAnswer

class TestRegLensPipeline(unittest.TestCase):
    
    def test_01_config(self):
        """Verifies configuration is loaded correctly."""
        self.assertIsNotNone(settings.QDRANT_HOST)
        self.assertIsNotNone(settings.DATABASE_URL)
        self.assertIn(settings.PARSER_TYPE, ["local", "unstructured_api"])
        print("[OK] Configuration test passed.")

    def test_02_text_utilities(self):
        """Tests parser text cleanup, chunking, and article regex."""
        # Test clean_text
        self.assertEqual(clean_text("  hello   world  "), "hello world")
        
        # Test article detection
        text1 = "Pursuant to Article 15 of MiFID II, algorithmic trading..."
        self.assertEqual(extract_article_number(text1), "Article 15")
        
        text2 = "As mentioned in Article 4(1), the following rules apply."
        self.assertEqual(extract_article_number(text2), "Article 4(1)")
        
        text3 = "No article mention here."
        self.assertIsNone(extract_article_number(text3))
        
        # Test chunking
        long_text = "A" * 1500
        chunks = chunk_text(long_text, chunk_size=1000, overlap=200)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 1000)
        self.assertEqual(len(chunks[1]), 700) # (1500 - 800)
        print("[OK] Text utilities test passed.")

    def test_03_query_routing(self):
        """Tests the rule-based query router."""
        # Test MifID II and temporal filter
        routing1 = route_query("Was algo trading allowed pre-2024 in MiFID II?")
        self.assertEqual(routing1["reg_names"], ["mifid_ii"])
        self.assertEqual(routing1["date_filter"], {"lte": "2023-12-31"})
        
        # Test Basel III and no date
        routing2 = route_query("What are the liquidity requirements under Basel 3?")
        self.assertEqual(routing2["reg_names"], ["basel_iii"])
        self.assertIsNone(routing2["date_filter"])
        
        # Test multiple regs and post date
        routing3 = route_query("Verify requirements in GDPR and Basel post-2024")
        self.assertIn("gdpr", routing3["reg_names"])
        self.assertIn("basel_iii", routing3["reg_names"])
        self.assertEqual(routing3["date_filter"], {"gte": "2025-01-01"})
        
        # Test general query
        routing4 = route_query("What is the penalty for compliance failure?")
        self.assertEqual(routing4["reg_names"], [])
        self.assertIsNone(routing4["date_filter"])
        print("[OK] Query routing test passed.")

    def test_04_constrained_json_parser(self):
        """Tests that the JSON output validator successfully parses and validates LLM schemas."""
        valid_json = """
        {
            "answer": "Algorithmic trading was permitted subject to authorization.",
            "source_articles": ["MiFID II Article 17"],
            "confidence_score": 0.95,
            "temporal_compliance": "Allowed"
        }
        """
        parsed = parse_and_validate_json(valid_json)
        self.assertIsInstance(parsed, RegulationAnswer)
        self.assertEqual(parsed.confidence_score, 0.95)
        self.assertEqual(parsed.temporal_compliance, "Allowed")
        self.assertEqual(len(parsed.source_articles), 1)
        
        # Test markdown wrapper handling
        wrapped_json = "```json\n" + valid_json + "\n```"
        parsed_wrapped = parse_and_validate_json(wrapped_json)
        self.assertEqual(parsed_wrapped.confidence_score, 0.95)
        
        # Test invalid json fallback
        invalid_json = "This is not json"
        parsed_fallback = parse_and_validate_json(invalid_json)
        self.assertIsInstance(parsed_fallback, RegulationAnswer)
        self.assertEqual(parsed_fallback.confidence_score, 0.0)
        self.assertIn("Error parsing LLM response", parsed_fallback.answer)
        print("[OK] Constrained JSON validator test passed.")

    @patch('src.indexing.embeddings.TextEmbedding')
    @patch('src.indexing.embeddings.SparseTextEmbedding')
    def test_05_embeddings(self, mock_sparse_class, mock_dense_class):
        """Tests that ONNX embeddings modules are loaded and produce outputs."""
        # Setup mocks
        mock_dense_instance = MagicMock()
        mock_dense_instance.embed.return_value = [MagicMock(tolist=lambda: [0.1, 0.2, 0.3])]
        mock_dense_class.return_value = mock_dense_instance
        
        mock_sparse_instance = MagicMock()
        mock_se = MagicMock()
        mock_se.indices.tolist.return_value = [1, 2]
        mock_se.values.tolist.return_value = [0.5, 0.9]
        mock_sparse_instance.embed.return_value = [mock_se]
        mock_sparse_class.return_value = mock_sparse_instance
        
        from src.indexing.embeddings import embed_dense, embed_sparse
        
        # Test dense
        dense_res = embed_dense(["hello"])
        self.assertEqual(dense_res, [[0.1, 0.2, 0.3]])
        
        # Test sparse
        sparse_res = embed_sparse(["hello"])
        self.assertEqual(sparse_res, [{"indices": [1, 2], "values": [0.5, 0.9]}])
        print("[OK] Embeddings generation mock test passed.")

if __name__ == "__main__":
    print("Running RegLens Scaffolding Unit Tests...")
    unittest.main()
