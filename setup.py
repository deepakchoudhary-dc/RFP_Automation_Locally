import sys
import requests
import ollama

def check_ollama_running(url="http://localhost:11434") -> bool:
    """Check if the local Ollama service is running."""
    try:
        response = requests.get(url, timeout=5)
        return response.status_code == 200
    except Exception:
        return False

def get_installed_models(client) -> list:
    """Retrieve list of names of installed local models."""
    try:
        models_info = client.list()
        models = []
        # Support both object-based response and dict-based response
        if hasattr(models_info, 'models'):
            for m in models_info.models:
                models.append(m.model)
        elif isinstance(models_info, dict) and 'models' in models_info:
            for m in models_info['models']:
                models.append(m.get('name', ''))
        return models
    except Exception as e:
        print(f"Error listing local models: {e}", file=sys.stderr)
        return []

def pull_model_if_missing(client, model_name: str) -> bool:
    """Check if a model exists locally, and pull it if missing."""
    installed = get_installed_models(client)
    
    # Normalize model names to avoid tag mismatch issues (e.g. gemma4:e4b vs gemma4:e4b:latest)
    exists = False
    for m in installed:
        if m == model_name or m.startswith(model_name + ":") or model_name.startswith(m + ":"):
            exists = True
            break

    if exists:
        print(f"Ollama model '{model_name}' is already available locally.")
        return True

    print(f"Model '{model_name}' not found locally. Attempting to pull...")
    try:
        current_digest = ""
        # Stream pull progress
        for progress in client.pull(model_name, stream=True):
            status = progress.get('status', '')
            completed = progress.get('completed', 0)
            if completed is None:
                completed = 0
            total = progress.get('total', 0)
            if total is None:
                total = 0
            digest = progress.get('digest', '')

            if digest != current_digest:
                if current_digest:
                    print()  # New line for new digest download
                current_digest = digest

            if total > 0:
                percent = (completed / total) * 100
                print(f"\rPulling {model_name}: {status} - {percent:.1f}% ({completed}/{total} bytes)", end="", flush=True)
            else:
                print(f"\rPulling {model_name}: {status}", end="", flush=True)
        print(f"\nSuccessfully pulled model '{model_name}'.")
        return True
    except Exception as e:
        print(f"\nFailed to pull model '{model_name}': {e}", file=sys.stderr)
        return False

def validate_environment(gen_model="gemma4:e4b", embed_model="nomic-embed-text"):
    """
    Validate Ollama connection, verify specified models are present or pulled.
    Returns (success_status, actual_generation_model, embedding_model).
    """
    print("Validating environment and local Ollama setup...")
    if not check_ollama_running():
        print("Error: Ollama service is not running locally.", file=sys.stderr)
        print("Please start Ollama (e.g., via Ollama Desktop or running 'ollama serve') and retry.", file=sys.stderr)
        return False, None, None

    client = ollama.Client()
    
    # 1. Verify embedding model
    embed_ok = pull_model_if_missing(client, embed_model)
    if not embed_ok:
        print(f"Warning: Could not pull embedding model '{embed_model}'. Ingestion may fail.", file=sys.stderr)

    # 2. Verify generation model
    gen_ok = pull_model_if_missing(client, gen_model)
    actual_gen = gen_model
    
    if not gen_ok:
        print("Attempting to find an alternative local model...")
        installed = get_installed_models(client)
        alternatives = [m for m in installed if embed_model not in m]
        if alternatives:
            actual_gen = alternatives[0]
            print(f"Using alternative generation model found locally: '{actual_gen}'")
        else:
            print("Error: No generation model is available locally, and pulling failed.", file=sys.stderr)
            return False, None, None

    print(f"Environment setup valid. Generation: '{actual_gen}', Embeddings: '{embed_model}'.")
    return True, actual_gen, embed_model

if __name__ == "__main__":
    success, gen, embed = validate_environment()
    if not success:
        sys.exit(1)
