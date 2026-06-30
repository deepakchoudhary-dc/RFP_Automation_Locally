import sys
import ollama
from ingestion import LocalKnowledgeBase

class RFPResponseEngine:
    def __init__(self, knowledge_base: LocalKnowledgeBase, model_name: str = "gemma4:e4b"):
        """Initialize the generator engine with knowledge base and model name."""
        self.knowledge_base = knowledge_base
        self.model_name = model_name

    def generate_response(self, question: str) -> dict:
        """
        Retrieves context blocks from knowledge base, queries LLM,
        cites source files, and returns draft response.
        """
        db = self.knowledge_base.get_vector_store()
        
        print(f"Retrieving context for question: '{question}'...")
        # Retrieve top 4 most relevant chunks
        try:
            retrieved_docs = db.similarity_search(question, k=4)
        except Exception as e:
            print(f"Error searching vector store: {e}", file=sys.stderr)
            retrieved_docs = []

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
    # Test stub
    pass
