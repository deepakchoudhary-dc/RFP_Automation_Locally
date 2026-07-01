# Local Automated RFP Response System

An offline, local-first RAG pipeline that reads past proposals, parses questions from new RFP documents, drafts responses using context search, and flags low-confidence answers for human review. Runs completely locally on Ollama.

## Setup Instructions

### 1. Install Ollama
Download and install Ollama for your operating system:
* **Windows / macOS / Linux**: Download from [ollama.com](https://ollama.com) and follow the installer instructions.
* Make sure the Ollama application is running (by default, it hosts an API endpoint at `http://localhost:11434`).

### 2. Pull Required Models
Open your terminal and run:
```bash
# Pull the generation model
ollama pull gemma4:e4b

# Pull the embedding model
ollama pull nomic-embed-text
```
*Note: If `gemma4:e4b` is not available or registered in Ollama's online library, the Python system will automatically fall back to the first available local model found on your system.*

### 3. Install Python Dependencies
Install the required packages using pip:
```bash
pip install -r requirements.txt
```

### 4. Folder Setup
The project initializes the following directories on execution if they are not already present:
* `data/past_proposals/`: Place your past proposal documents (PDF, DOCX, TXT, XLSX) here. They will serve as the knowledge base.
* `input/`: Place your new target RFP document (e.g. `new_rfp.pdf`) here.
* `output/`: The generated draft responses will be written here as `draft_response.md`.

### 5. Running the Application

You can run the system in two ways:

#### Option A: Interactive Web UI (Streamlit)
Launch the modern, responsive web dashboard:
```bash
streamlit run app.py
```
This opens a browser tab with:
- **System Dashboard**: Showing model statuses and vector database stats.
- **Knowledge Ingestion**: Upload proposals directly through the browser.
- **RFP Parser**: Upload, parse, and review questions visually.
- **Response Builder**: Batch generate responses, edit them live, and download the finished Markdown document.

#### Option B: Command Line (CLI Orchestrator)
Execute the simple workflow orchestrator script directly:
```bash
python main.py
```
This script will:
1. Validate that Ollama is running and models are installed.
2. Ingest all documents from `./data/past_proposals/` and save embeddings into `./local_vector_db/`.
3. Parse `./input/new_rfp.pdf` (or another file in `./input/`) and extract questions.
4. Generate responses using retrieved context from the database.
5. Save the output to `./output/draft_response.md`, highlighting low-confidence responses that need review with a `⚠️` flag.

