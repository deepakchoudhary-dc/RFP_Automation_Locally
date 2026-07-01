import sys
import numpy as np
import ollama
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from ingestion import LocalKnowledgeBase

class HybridRetriever:
    def __init__(self, knowledge_base: LocalKnowledgeBase):
        """Initialize the hybrid search engine with vector and keyword databases."""
        self.knowledge_base = knowledge_base
        self.db = knowledge_base.get_vector_store()
        
        # Pull all indexed document chunks to construct the BM25 lexical vocabulary
        print("Constructing lexical BM25 index from database documents...")
        self.documents = self.knowledge_base.get_all_documents()
        
        if self.documents:
            # Tokenize document content for BM25 calculation
            self.tokenized_corpus = [doc.page_content.lower().split() for doc in self.documents]
            self.bm25 = BM25Okapi(self.tokenized_corpus)
            print(f"BM25 lexical index initialized with {len(self.documents)} text chunks.")
        else:
            self.tokenized_corpus = []
            self.bm25 = None
            print("Notice: BM25 index is empty. No documents currently indexed in vector DB.")

    def retrieve(self, query: str, top_k: int = 10) -> list[Document]:
        """
        Retrieves top candidate documents combining dense semantic search (ChromaDB)
        and sparse lexical search (BM25) via Reciprocal Rank Fusion (RRF).
        """
        # Refresh document corpus in case new files were indexed during session
        all_docs = self.knowledge_base.get_all_documents()
        if len(all_docs) != len(self.documents):
            self.documents = all_docs
            self.tokenized_corpus = [doc.page_content.lower().split() for doc in self.documents]
            if self.tokenized_corpus:
                self.bm25 = BM25Okapi(self.tokenized_corpus)
            else:
                self.bm25 = None

        # 1. Retrieve semantic vector matches
        try:
            vector_docs = self.db.similarity_search(query, k=top_k * 2)
        except Exception as e:
            print(f"Vector search failed: {e}", file=sys.stderr)
            vector_docs = []

        # 2. Retrieve lexical BM25 matches
        bm25_docs = []
        if self.bm25 and self.documents:
            try:
                tokenized_query = query.lower().split()
                scores = self.bm25.get_scores(tokenized_query)
                
                # To prevent N=2 / small corpus IDF=0 issues:
                # We identify any document that contains at least one query term.
                # If a document contains a query term, it's a valid lexical match, 
                # even if the mathematical score is 0.0 or negative.
                matching_docs_with_scores = []
                for idx, doc in enumerate(self.documents):
                    # Check overlap
                    doc_tokens = set(doc.page_content.lower().split())
                    overlap = doc_tokens.intersection(tokenized_query)
                    if overlap:
                        # Give it a small score boost if it has actual overlap to separate it from non-matching
                        score = scores[idx] + len(overlap) * 1.0
                        matching_docs_with_scores.append((doc, score))
                
                # Sort matching docs by score descending
                matching_docs_with_scores.sort(key=lambda x: x[1], reverse=True)
                bm25_docs = [item[0] for item in matching_docs_with_scores[:top_k * 2]]
            except Exception as e:
                print(f"BM25 search failed: {e}", file=sys.stderr)
                bm25_docs = []

        # 3. Reciprocal Rank Fusion (RRF) rank merger
        # Formula: Score = sum(1 / (60 + rank))
        rrf_scores = {}
        
        def merge_list_ranks(doc_list):
            for rank, doc in enumerate(doc_list):
                # Use unique chunk_id or page_content hash as collection key
                key = doc.metadata.get('chunk_id') or doc.page_content
                if key not in rrf_scores:
                    rrf_scores[key] = (doc, 0.0)
                
                doc_obj, score = rrf_scores[key]
                rrf_scores[key] = (doc_obj, score + (1.0 / (60.0 + rank + 1)))

        merge_list_ranks(vector_docs)
        merge_list_ranks(bm25_docs)

        # Sort merged documents by fusion scores descending
        sorted_candidates = sorted(rrf_scores.values(), key=lambda x: x[1], reverse=True)
        merged_docs = [item[0] for item in sorted_candidates]
        
        return merged_docs

class LocalReRanker:
    def __init__(self):
        """Attempts to load a local Cross-Encoder for contextual query-document scoring."""
        self.enabled = False
        try:
            from sentence_transformers import CrossEncoder
            import torch
            
            # Auto-detect hardware accelerator
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Loading local Cross-Encoder re-ranker ('cross-encoder/ms-marco-MiniLM-L-6-v2') on device: {device}...")
            
            # Loading local weights
            self.model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device=device)
            self.enabled = True
            print("Cross-Encoder re-ranker initialized successfully.")
        except Exception as e:
            print(f"Warning: Could not initialize Cross-Encoder re-ranker ({e}).")
            print("System will automatically fall back to raw RRF Rank scores (normal operations offline).")

    def rank(self, query: str, documents: list[Document], top_n: int = 4) -> list[Document]:
        """Scores query-document pairs, sorting chunks by context relevance."""
        if not self.enabled or not documents:
            return documents[:top_n]
            
        try:
            # Build evaluation pairs: [[query, doc_text], [query, doc_text]]
            eval_pairs = [[query, doc.page_content] for doc in documents]
            scores = self.model.predict(eval_pairs)
            
            # Sort documents by predicted scores descending
            ranked_indices = np.argsort(scores)[::-1]
            return [documents[idx] for idx in ranked_indices[:top_n]]
        except Exception as e:
            print(f"Warning: Local re-ranking failed during runtime: {e}. Falling back to RRF rank order.", file=sys.stderr)
            return documents[:top_n]

class RFPResponseEngine:
    def __init__(self, knowledge_base: LocalKnowledgeBase, model_name: str = "gemma4:e4b"):
        """Initialize the generator engine with knowledge base and model name."""
        self.knowledge_base = knowledge_base
        self.model_name = model_name
        
        # Initialize Hybrid search components
        self.hybrid_retriever = HybridRetriever(self.knowledge_base)
        self.reranker = LocalReRanker()

    def generate_response(self, question: str) -> dict:
        """
        Retrieves context blocks using Hybrid Search, ranks them via Cross-Encoder,
        queries local LLM, and flags responses.
        """
        print(f"Retrieving context for question: '{question}'...")
        
        # 1. Retrieve candidates via Hybrid Search (Vector + BM25)
        candidates = self.hybrid_retriever.retrieve(question, top_k=12)
        
        # 2. Re-rank retrieved candidates using local Cross-Encoder (takes top 4)
        retrieved_docs = self.reranker.rank(question, candidates, top_n=4)

        # Construct context text and compile list of source file citations
        context_parts = []
        citations = set()
        
        for idx, doc in enumerate(retrieved_docs):
            src_file = doc.metadata.get('source_file', 'unknown')
            citations.add(src_file)
            context_parts.append(
                f"--- Context block {idx+1} [Source File: {src_file}] ---\n"
                f"{doc.page_content}"
            )
            
        context_text = "\n\n".join(context_parts) if context_parts else "No context available."
        
        system_prompt = (
            "You are an RFP response generator. Answer the question using ONLY the provided context. "
            "If the answer is not in the context, state 'Information not found in knowledge base' and do not hallucinate. "
            "Cite the source file from the metadata in your response."
        )

        user_prompt = (
            f"Context:\n"
            f"{context_text}\n\n"
            f"Question: {question}\n\n"
            f"Provide a clear, detailed response matching the question requirements based strictly on the context above."
        )

        print(f"Generating answer with model '{self.model_name}'...")
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                options={"temperature": 0.0}  # Deterministic, non-hallucinated responses
            )
            
            answer = response.get('message', {}).get('content', '').strip()
            if not answer:
                answer = "Information not found in knowledge base"
                
        except Exception as e:
            print(f"LLM generation failed: {e}", file=sys.stderr)
            answer = f"Error generating answer: {e}"

        # Flag low-confidence answers (where the LLM states 'Information not found')
        # Check case insensitively for "information not found"
        is_low_confidence = "information not found" in answer.lower()

        return {
            "question": question,
            "answer": answer,
            "citations": sorted(list(citations)),
            "low_confidence": is_low_confidence
        }

if __name__ == "__main__":
    pass
