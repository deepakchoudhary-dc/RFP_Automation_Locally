import os
import sys
import datetime
from setup import validate_environment
from ingestion import LocalKnowledgeBase
from parser import extract_rfp_questions
from generator import RFPResponseEngine

def ensure_directory_structure():
    """Ensure that the necessary project folders exist."""
    folders = ["./data/past_proposals", "./input", "./output", "./local_vector_db"]
    for f in folders:
        if not os.path.exists(f):
            os.makedirs(f, exist_ok=True)
            print(f"Created folder: '{f}'")

def main():
    print("=== Automated RFP Response System ===")
    
    # 1. Initialize directory structure
    ensure_directory_structure()

    # 2. Validate environment & setup models
    # Set default model parameters (can be adjusted or fallback if not installed)
    gen_model = "gemma4:e4b"
    embed_model = "nomic-embed-text"
    
    env_ok, actual_gen_model, embed_model = validate_environment(
        gen_model=gen_model,
        embed_model=embed_model
    )
    if not env_ok:
        print("Error: Environment validation failed. Exiting.", file=sys.stderr)
        sys.exit(1)

    # 3. Initialize/Load Knowledge Base
    data_dir = "./data/past_proposals"
    kb = LocalKnowledgeBase(persist_dir="./local_vector_db", embed_model=embed_model)
    
    # Ingest past proposals if any files exist
    files_in_data = [
        f for f in os.listdir(data_dir)
        if os.path.isfile(os.path.join(data_dir, f)) and not f.startswith('.')
    ]
    if files_in_data:
        print(f"Ingesting past proposals from '{data_dir}'...")
        kb.ingest_folder(data_dir)
    else:
        print(f"Notice: No past proposals found in '{data_dir}'. Database will not receive new context.")

    # 4. Load New RFP
    # Search for any PDF/DOCX/TXT/XLSX file in the input directory if new_rfp.pdf does not exist
    rfp_path = "./input/new_rfp.pdf"
    if not os.path.exists(rfp_path):
        input_files = [
            f for f in os.listdir("./input")
            if os.path.isfile(os.path.join("./input", f)) and not f.startswith('.')
        ]
        if input_files:
            rfp_path = os.path.join("./input", input_files[0])
            print(f"Target 'new_rfp.pdf' not found. Ingesting alternative RFP: '{rfp_path}'")
        else:
            print(f"Error: No RFP document found in './input'.", file=sys.stderr)
            print(f"Please place your target RFP document at '{rfp_path}' and run again.", file=sys.stderr)
            sys.exit(1)

    # 5. Extract questions
    try:
        questions = extract_rfp_questions(rfp_path, model_name=actual_gen_model)
    except Exception as e:
        print(f"Error extracting questions from RFP: {e}", file=sys.stderr)
        sys.exit(1)

    if not questions:
        print("No questions or requirements extracted from the RFP. Exiting.")
        sys.exit(0)

    # 6. Generate Answers
    engine = RFPResponseEngine(knowledge_base=kb, model_name=actual_gen_model)
    responses = []
    
    for idx, q_obj in enumerate(questions):
        q_id = q_obj.get('id', str(idx + 1))
        question_text = q_obj.get('question', '')
        q_type = q_obj.get('type', 'general')

        if not question_text:
            continue

        print(f"\nProcessing [{q_id}] ({q_type}): {question_text[:60]}...")
        resp = engine.generate_response(question_text)
        
        # Inject metadata from extraction
        resp['id'] = q_id
        resp['type'] = q_type
        responses.append(resp)

    # 7. Write Draft Document
    output_path = "./output/draft_response.md"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    total_q = len(responses)
    low_conf_count = sum(1 for r in responses if r['low_confidence'])
    completed_count = total_q - low_conf_count

    print(f"\nWriting final draft to '{output_path}'...")
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("# Draft RFP Response\n\n")
            f.write(f"- **Generated on**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"- **Source RFP**: {os.path.basename(rfp_path)}\n")
            f.write(f"- **Model**: `{actual_gen_model}`\n")
            f.write(f"- **Embeddings**: `{embed_model}`\n\n")
            
            f.write("## Status Summary\n\n")
            f.write(f"- **Total Questions**: {total_q}\n")
            f.write(f"- **Drafts Ready**: {completed_count}\n")
            f.write(f"- **Low Confidence (Human Review Required)**: {low_conf_count} ⚠️\n\n")
            f.write("---\n\n")
            
            f.write("## Responses\n\n")
            for r in responses:
                status_str = "⚠️ REQUIRES REVIEW" if r['low_confidence'] else "✅ COMPLETED"
                f.write(f"### Question {r['id']} ({r['type']})\n")
                f.write(f"- **Status**: {status_str}\n")
                
                citations_str = ", ".join([f"`{c}`" for c in r['citations']]) if r['citations'] else "None"
                f.write(f"- **Citations**: {citations_str}\n\n")
                
                f.write("**Question:**\n")
                f.write(f"> {r['question']}\n\n")
                
                f.write("**Draft Response:**\n")
                f.write(f"{r['answer']}\n\n")
                f.write("---\n\n")
                
        print("Success! Automated RFP response generation completed.")
        
    except IOError as e:
        print(f"IO Error writing response file: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
