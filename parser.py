import os
import sys
import json
import re
import ollama

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

def clean_and_parse_json(raw_text: str) -> list:
    """
    Cleans raw LLM response text and parses it into a JSON list.
    Handles Markdown JSON wrapping and other common output formats.
    """
    cleaned = raw_text.strip()
    
    # Extract content between ```json and ``` or ``` and ```
    markdown_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', cleaned)
    if markdown_match:
        cleaned = markdown_match.group(1).strip()
        
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            # If it wrapped the list in an object, try to extract the list
            for key, value in data.items():
                if isinstance(value, list):
                    return value
            return [data]
    except json.JSONDecodeError:
        # Final fallback: search for anything matching [...]
        array_match = re.search(r'(\[\s*\{[\s\S]*\}\s*\])', cleaned)
        if array_match:
            try:
                return json.loads(array_match.group(1))
            except json.JSONDecodeError:
                pass
                
    raise ValueError(f"Unable to parse valid JSON from LLM response:\n{raw_text}")

def extract_rfp_questions(file_path: str, model_name: str = "gemma4:e4b") -> list:
    """
    Ingests a new RFP document (PDF/DOCX/TXT/XLSX), reads its contents,
    and extracts all questions/requirements as a structured JSON list using Ollama.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"RFP document not found: {file_path}")

    print(f"Reading RFP document for question extraction: {file_path}...")
    ext = os.path.splitext(file_path)[1].lower()
    
    # Select appropriate document loader
    try:
        if ext == '.pdf':
            loader = PyPDFLoader(file_path)
            docs = loader.load()
        elif ext in ('.docx', '.doc'):
            import docx
            doc = docx.Document(file_path)
            text = "\n".join([p.text for p in doc.paragraphs])
            docs = [Document(page_content=text, metadata={"source": file_path})]
        elif ext in ('.txt', '.md'):
            loader = TextLoader(file_path, encoding='utf-8')
            docs = loader.load()
        elif ext in ('.xlsx', '.xls'):
            import pandas as pd
            xl = pd.ExcelFile(file_path)
            docs = []
            for sheet_name in xl.sheet_names:
                df = xl.parse(sheet_name)
                text = df.to_string(index=False)
                docs.append(Document(page_content=text, metadata={"source": file_path, "sheet_name": sheet_name}))
        else:
            raise ValueError(f"Unsupported file format: {ext}")
    except Exception as e:
        print(f"Error loading RFP document: {e}", file=sys.stderr)
        raise

    # Concatenate all page contents
    document_text = "\n".join([doc.page_content for doc in docs])
    
    if not document_text.strip():
        print("Warning: Document content is empty.", file=sys.stderr)
        return []

    print(f"Document parsed successfully ({len(document_text)} characters). Querying LLM...")
    
    system_prompt = (
        "You are an RFP analyzer. Extract every question, requirement, and attachment request from the text. "
        "Output ONLY a valid JSON list of objects: [{'id': '1.1', 'question': '...', 'type': 'technical/security/commercial'}]. "
        "Do not add conversational text."
    )

    try:
        # Requesting format='json' instructs Ollama to enforce valid JSON grammar output.
        # This completely avoids LLM parsing slop.
        response = ollama.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Extract questions from the following text:\n\n{document_text}"}
            ],
            options={"temperature": 0.0},  # Low temperature for extraction accuracy
            format="json"
        )
        
        raw_output = response.get('message', {}).get('content', '')
        if not raw_output:
            raise ValueError("Ollama returned an empty response.")
            
        questions = clean_and_parse_json(raw_output)
        print(f"Successfully extracted {len(questions)} questions.")
        return questions
        
    except Exception as e:
        print(f"LLM extraction error: {e}", file=sys.stderr)
        raise

if __name__ == "__main__":
    pass
