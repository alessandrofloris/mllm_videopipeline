import argparse
import sys
import os
from dotenv import load_dotenv
from pathlib import Path

import filter_frames as fframes # modulo per filtraggio dei frame
import extract_frames as eframes # modulo per l'estrazione dei frame
import mllm # modulo per effettuare chiamate api a gpt
from config import prompt


def parse_args():
    '''
        Questa funzione serve per eseguire il parsing degli argomenti passati allo script.
        I possibili argomenti sono i seguenti:

        --video_path <path-del-video>
        --frame_e_mode <modalita-estrazione> [scalare]
        --frames_path <path-cartella-dei-frame>
        --frames_f_mode <modalita-filtraggio> [scalare]

        Le flag "--video_path" e "-frames_path" sono mutualmente esclusive, ed è obbligatorio 
        utilizzare almeno una di loro per specificare al programma da dove prendere i dati in input.

        Se si vuole utilizzare un video come input è possibile specificare anche la flag "--frame_e_mode"
        che sta per frame extraction mode; se non viene specificata verrà utilizzata la modalità di default
        con i parametri di default.

        La flag "--frames_f_mode" se specificata permette di indicare quale modalità di filtraggio 
        applicare sui frame, altrimenti viene utilizzata quella di default con i parametri di default. 

        La funzione restituisce un dizionario contenente la configurazione richiesta dall'utente.
    '''

    parser = argparse.ArgumentParser(description="Pipeline options")

    # creazione di un gruppo di argomenti mutualmente esclusivo
    # con gli argomenti --video_path e --frames_path
    input_group = parser.add_mutually_exclusive_group(required=True)

    # definisco l'argomento --video_path
    input_group.add_argument(
        "--video_path",
        help="Path of the video to be used for the analysis"
    )

    # definisco l'argomento --frames_path
    input_group.add_argument(
        "--frames_path",
        help="Path to a folder containing extracted frames to be processed"
    )

    # definisco l'argomento --frame_f_mode per il filtraggio dei frames
    # le varie opzioni valide sono:
    # --frame_f_mode none
    # --frame_f_mode <global/block> n
    parser.add_argument(
        "--frame_f_mode",
        nargs='+',
        required=False,
        help="Frame filtering mode: 'none', 'global <number_of_frames>', or 'n <number_of_frames>'"
    )

    # definisco l'argomento --frame_e_mode per l'estrazione dei frames
    # le varie opzioni valide sono:
    # --frame_e_mode all
    # --frame_e_mode <sec/n> n
    parser.add_argument(
        "--frame_e_mode",
        nargs='+',
        required=False,
        help="Frame extraction mode: 'all', 'sec <seconds>', or 'n <number_of_frames>'"
    )

    args = parser.parse_args()

    # conterra la configurazione passata tramite argomenti  
    config = {} 

    
    if args.video_path:
        # se si richidede di utilizzare un video come input

        config["input_type"] = "video"
        config["video_path"] = args.video_path

        # Handle frame extraction mode if provided
        mode = args.frame_e_mode
        if mode is not None:

            mode_type = mode[0]  # First part of the mode argument, e.g., 'sec', 'n', or 'all'

            if mode_type == 'all':
                # 'all' mode should not be followed by a value
                if len(mode) > 1:
                    sys.exit("Errore: 'all' does not require additional arguments.")
                config['mode'] = 'all'

            elif mode_type in ['sec', 'n']:
                # 'sec' and 'n' modes must be followed by an integer
                if len(mode) != 2 or not mode[1].isdigit():
                    sys.exit(f"Errore: '{mode_type}' requires an integer value.")
                config['mode'] = mode_type
                config['value'] = int(mode[1])  # Convert the value to integer

            else:
                # Invalid mode provided
                sys.exit("Errore: unrecognized mode. Use 'all', 'sec <int>' or 'n <int>'.")
    
    elif args.frames_path:
        # se si richidede di utilizzare una sequenza di frames come input 

        config["input_type"] = "frames"
        config["frames_path"] = args.frames_path

    # Handle frame filtering mode if provided
    mode = args.frame_f_mode
    if mode is not None:

        mode_type = mode[0]  # First part of the mode argument, e.g., 'none', 'global', or 'block'

        if mode_type == 'none':
            # 'none' mode should not be followed by a value
            if len(mode) > 1:
                sys.exit("Errore: 'none' does not require additional arguments.")
            config['f_mode'] = 'none'

        elif mode_type in ['global', 'block']:
            # 'global' and 'block' modes must be followed by an integer
            if len(mode) != 2 or not mode[1].isdigit():
                sys.exit(f"Errore: '{mode_type}' requires an integer value.")
            config['f_mode'] = mode_type
            config['f_value'] = int(mode[1])  # Convert the value to integer

        else:
            # Invalid mode provided
            sys.exit("Errore: unrecognized mode. Use 'none', 'global <int>' or 'block <int>'.")

    return config  # Return the parsed configuration

def main():

    # Parse user arguments and get config dictionary
    config = parse_args()

    # 1) FRAME EXTRACTION 

    if config.get("input_type") == "video":

        video_path = config.get("video_path")
        mode = config.get("mode")

        # Call frame extraction based on the selected mode
        if mode in ['sec', 'n']:
            # Modes with numeric values
            frames_path = eframes.extract_frames(video_path, extraction_mode=mode, extraction_mode_n=config['value'])
        elif mode == 'all':
            # Extract all frames
            frames_path = eframes.extract_frames(video_path, extraction_mode=mode)
        else:
            # Default case (no mode provided)
            frames_path = eframes.extract_frames(video_path)
    
    else:

        frames_path = config.get("frames_path") # mi assicuro che sia un oggetto di tipo Path
    
    frames_path = Path(frames_path)

    # 2) FRAME FILTERING BASED ON FEATURES

    mode = config.get("f_mode")

    # Call frame extraction based on the selected mode
    if mode in ['global', 'block']:
        # Modes with numeric values
        filtered_frames = fframes.filter_frames(frames_path, filter_mode=mode, filter_mode_n=config.get("f_value"))
    elif mode == 'none':
        filtered_frames = fframes.filter_frames(frames_path, filter_mode=mode)
    else:
        # Default case (no mode provided)
        filtered_frames = fframes.filter_frames(frames_path)


    # 3) INFERENCE WITH MLLM

    load_dotenv()  # Carica le variabili dal file .env
    api_key = os.getenv("OPENAI_API_KEY")

    sequence_paths = [str(frames_path / frame) for frame in filtered_frames]
    output = mllm.inference(sequence_paths, prompt, api_key)
    
    # 4) PRINTING RESULTS
    print("----- Experiment Data -----")
    print(f"Video path: {video_path}")
    print(f"Configuration: {config}")
    print("----- Inference Output -----")
    print(output)


# Entry point of the script
if __name__ == "__main__":
    main()