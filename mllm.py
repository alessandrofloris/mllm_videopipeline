import base64
import os
import time
from typing import List
from openai import OpenAI

def encode_image_to_base64(image_path: str) -> str:
    """
    Codifica un'immagine in base64.
    
    Args:
        image_path (str): Percorso dell'immagine
        
    Returns:
        str: Immagine codificata in base64
    """
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def inference(frame_paths: List[str], prompt: str, api_key: str = None, model: str = "gpt-4o") -> str:
    """
    Analizza una sequenza di frame utilizzando GPT tramite API OpenAI.
    
    Args:
        frame_paths (List[str]): Lista dei percorsi dei frame da analizzare
        prompt (str): Prompt per l'analisi della sequenza
        api_key (str, optional): Chiave API OpenAI. Se None, usa la variabile d'ambiente OPENAI_API_KEY
        model (str): Modello da utilizzare (default: "gpt-4o")
        
    Returns:
        str: Risposta del modello
        
    Raises:
        FileNotFoundError: Se uno dei frame non esiste
        ValueError: Se la lista dei frame è vuota
        Exception: Per errori nell'API di OpenAI
    """
    if not frame_paths:
        raise ValueError("La lista dei frame non può essere vuota")
    
    # Verifica che tutti i file esistano
    for path in frame_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Frame non trovato: {path}")
    
    # Inizializza il client OpenAI
    client = OpenAI(api_key=api_key)
    
    # Prepara il contenuto del messaggio
    content = [{"type": "text", "text": prompt}]
    
    # Aggiungi tutti i frame come immagini
    for frame_path in frame_paths:
        # Determina il tipo MIME dell'immagine
        file_extension = os.path.splitext(frame_path)[1].lower()
        mime_type_map = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.webp': 'image/webp'
        }
        mime_type = mime_type_map.get(file_extension, 'image/jpeg')
        
        # Codifica l'immagine
        base64_image = encode_image_to_base64(frame_path)
        
        # Aggiungi l'immagine al contenuto
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{base64_image}"
            }
        })
    
    try:
        print("Chiamata all'api...")

        start_time = time.time()

        # Effettua la chiamata all'API
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": content
                }
            ],
            max_tokens=4000
        )

        end_time = time.time()
        elapsed = end_time - start_time
        
        # Print del numero di token
        print("----- MLLM Info -----")
        print("MLLM: gpt-4o")
        print(f"Numero di token in input: {response.usage.prompt_tokens}")
        print(f"Numero di token in output: {response.usage.completion_tokens}")
        print(f"Tempo di risposta: {elapsed} secondi")

        return response.choices[0].message.content
        
    except Exception as e:
        raise Exception(f"Errore nell'API OpenAI: {str(e)}")