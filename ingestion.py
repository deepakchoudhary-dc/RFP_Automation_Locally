import os
import sys
import time
import uuid
import pandas as pd
import tiktoken

from langchain_core.documents import Document

# Robust imports to support varying LangChain versions
try:
    from langchain_ollama import OllamaEmbeddings
except ImportError:
    from langchain_community.embeddings import OllamaEmbeddings

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

# Document loaders fallback
from langchain_community.document_loaders import TextLoader

class SimpleTokenTextSplitter:
    def __init__(self, chunk_size=500, chunk_overlap=50, encoding_name="cl100k_base"):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        try:
            self.encoding = tiktoken.get_encoding(encoding_name)
        except Exception:
            self.encoding = tiktoken.get_encoding("gpt-2")  # Fallcopy encoding

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """Split a list of documents into token-based chunks."""
        split_docs = []
        for doc in documents:
            text = doc.page_content
            tokens = self.encoding.encode(text)
            num_tokens = len(tokens)
            
            if num_tokens <= self.chunk_size:
                split_docs.append(doc)
                continue
                
            start = 0
            while start < num_tokens:
                end = min(start + self.chunk_size, num_tokens)
                chunk_tokens = tokens[start:end]
                chunk_text = self.encoding.decode(chunk_tokens)
                
                # Copy and retain metadata
                meta = doc.metadata.copy()
                split_docs.append(Document(page_content=chunk_text, metadata=meta))
                
                start += (self.chunk_size - self.chunk_overlap)
                if end == num_tokens:
                    break
        return split_docs

class LocalKnowledgeBase:
    def __init__(self, persist_dir="./local_vector_db", embed_model="nomic-embed-text"):
        """Initialize the local knowledge base with ChromaDB and Ollama Embeddings."""
        self.persist_dir = persist_dir
        self.embed_model = embed_model
        print(f"Initializing embedding model '{self.embed_model}'...")
        self.embeddings = OllamaEmbeddings(model=self.embed_model)
        
        # Load or create the persistent database
        print(f"Loading persistent database from '{self.persist_dir}'...")
        self.db = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings
        )

    def get_vector_store(self):
        """Returns the active vector store instance."""
        return self.db

    def get_all_documents(self) -> list[Document]:
        """Fetches all documents currently stored in the vector database."""
        try:
            results = self.db.get()
            docs = []
            ids = results.get("ids", [])
            texts = results.get("documents", [])
            metadatas = results.get("metadatas", [])
            
            for idx in range(len(ids)):
                text = texts[idx] if idx < len(texts) else ""
                meta = metadatas[idx] if idx < len(metadatas) else {}
                docs.append(Document(page_content=text, metadata=meta))
            return docs
        except Exception as e:
            print(f"Error fetching all documents from db: {e}", file=sys.stderr)
            return []

    def _load_excel(self, file_path: str) -> list[Document]:
        """Loads Excel file using UnstructuredExcelLoader with a robust pandas fallback."""
        try:
            from langchain_community.document_loaders import UnstructuredExcelLoader
            loader = UnstructuredExcelLoader(file_path, mode="elements")
            return loader.load()
        except Exception as e:
            print(f"UnstructuredExcelLoader failed for {file_path} (likely missing system libs): {e}")
            print("Falling back to pandas Excel parser...")
            try:
                xl = pd.ExcelFile(file_path)
                docs = []
                for sheet_name in xl.sheet_names:
                    df = xl.parse(sheet_name)
                    text = df.to_string(index=False)
                    metadata = {"source": file_path, "sheet_name": sheet_name}
                    docs.append(Document(page_content=text, metadata=metadata))
                return docs
            except Exception as ex:
                print(f"Pandas fallback Excel parser failed: {ex}", file=sys.stderr)
                return []

    def _load_docx(self, file_path: str) -> list[Document]:
        """Loads Word document using docx library with Docx2txtLoader fallback."""
        try:
            import docx
            doc = docx.Document(file_path)
            text = "\n".join([p.text for p in doc.paragraphs])
            return [Document(page_content=text, metadata={"source": file_path})]
        except Exception as e:
            print(f"Direct docx parser failed for {file_path}: {e}")
            try:
                from langchain_community.document_loaders import Docx2txtLoader
                loader = Docx2txtLoader(file_path)
                return loader.load()
            except Exception as ex:
                print(f"Docx2txtLoader fallback failed: {ex}", file=sys.stderr)
                return []

    def _load_pdf_layout_aware(self, file_path: str) -> list[Document]:
        """Loads PDF document using layout-aware pdfplumber table extraction, falling back to PyPDFLoader."""
        try:
            import pdfplumber
            docs = []
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text() or ""
                    
                    # Extract tables layout-accurately
                    tables = page.extract_tables()
                    if tables:
                        table_markdowns = []
                        for table in tables:
                            if not table:
                                continue
                            # Clean empty rows
                            cleaned = [[str(cell or "").strip() for cell in row] for row in table if any(row)]
                            if not cleaned:
                                continue
                            
                            # Formulate markdown representation
                            headers = cleaned[0]
                            rows = cleaned[1:]
                            
                            md = "| " + " | ".join(headers) + " |\n"
                            md += "| " + " | ".join(["---"] * len(headers)) + " |\n"
                            for row in rows:
                                if len(row) < len(headers):
                                    row += [""] * (len(headers) - len(row))
                                md += "| " + " | ".join(row[:len(headers)]) + " |\n"
                            
                            table_markdowns.append(md)
                        
                        if table_markdowns:
                            page_text += "\n\n### Extracted Tables:\n" + "\n\n".join(table_markdowns)

                    metadata = {"source": file_path, "page": page_num + 1}
                    docs.append(Document(page_content=page_text, metadata=metadata))
            return docs
        except Exception as e:
            print(f"pdfplumber layout-aware parser failed for {file_path}: {e}", file=sys.stderr)
            print("Falling back to standard PyPDFLoader...")
            try:
                from langchain_community.document_loaders import PyPDFLoader
                loader = PyPDFLoader(file_path)
                return loader.load()
            except Exception as ex:
                print(f"PyPDFLoader fallback failed: {ex}", file=sys.stderr)
                return []

    def load_document(self, file_path: str) -> list[Document]:
        """Load single document based on extension."""
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == '.pdf':
                return self._load_pdf_layout_aware(file_path)
            elif ext in ('.docx', '.doc'):
                return self._load_docx(file_path)
            elif ext in ('.xlsx', '.xls'):
                return self._load_excel(file_path)
            elif ext in ('.txt', '.md'):
                loader = TextLoader(file_path, encoding='utf-8')
                return loader.load()
            else:
                print(f"Unsupported file format: {ext} for file: {file_path}", file=sys.stderr)
                return []
        except Exception as e:
            print(f"Error loading file {file_path}: {e}", file=sys.stderr)
            return []

    def ingest_folder(self, folder_path: str) -> int:
        """
        Ingests all valid documents in the given folder path.
        Splits content, computes embeddings, adds metadata, and stores in database.
        Returns the number of chunks added.
        """
        if not os.path.exists(folder_path):
            print(f"Warning: Folder '{folder_path}' does not exist. Creating empty folder.")
            os.makedirs(folder_path, exist_ok=True)
            return 0

        files = []
        for root, _, filenames in os.walk(folder_path):
            for f in filenames:
                ext = os.path.splitext(f)[1].lower()
                if ext in ('.pdf', '.docx', '.doc', '.xlsx', '.xls', '.txt', '.md'):
                    files.append(os.path.join(root, f))

        if not files:
            print(f"No valid files found in '{folder_path}' for ingestion.")
            return 0

        print(f"Found {len(files)} files to ingest from '{folder_path}'.")
        total_chunks = 0
        
        # Using custom SimpleTokenTextSplitter to avoid importing spacy
        splitter = SimpleTokenTextSplitter(chunk_size=500, chunk_overlap=50)

        for f_path in files:
            print(f"Ingesting file: {f_path}...")
            raw_docs = self.load_document(f_path)
            if not raw_docs:
                continue

            # Split raw documents into chunks
            chunks = splitter.split_documents(raw_docs)
            if not chunks:
                continue

            # Enrich chunks with specified metadata
            timestamp = time.time()
            filename = os.path.basename(f_path)
            
            for idx, chunk in enumerate(chunks):
                chunk.metadata['source_file'] = filename
                chunk.metadata['timestamp'] = timestamp
                chunk.metadata['chunk_id'] = f"{filename}_chunk_{idx}_{uuid.uuid4().hex[:6]}"

            # Add vectors to Chroma
            self.db.add_documents(chunks)
            total_chunks += len(chunks)
            print(f"Successfully processed {len(chunks)} chunks from '{filename}'.")

        print(f"Ingestion complete. Total chunks loaded: {total_chunks}")
        return total_chunks

if __name__ == "__main__":
    kb = LocalKnowledgeBase()
    kb.ingest_folder("./data/past_proposals")
