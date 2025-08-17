# --- 1. IMPORTAZIONI ---
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import DonutProcessor, VisionEncoderDecoderModel, VisionEncoderDecoderConfig
from PIL import Image
import pandas as pd
import os
import time
# from tqdm.auto import tqdm # Decommenta se vuoi usare la barra di progresso

# --- 2. CONFIGURAZIONE / IPERPARAMETRI ---
# Percorsi - !!! MODIFICA QUESTI !!!
BASE_DATA_DIR = r"C:\Users\night\PycharmProjects\MachineLearning\dataset_demanio_final"
ANNOTATIONS_CSV_DIR = r"C:\Users\night\PycharmProjects\MachineLearning\dataset_demanio_final\annotations"

# Nomi dei file CSV - Assicurati che corrispondano ai tuoi file salvati
TRAIN_CSV_FILENAME = "training_annotations.csv"
VAL_CSV_FILENAME = "validation_annotations.csv"
# TEST_CSV_FILENAME = "test_annotations.csv" # Se hai un test set

# Parametri del modello e del training
MODEL_NAME = "naver-clova-ix/donut-base"
MAX_TARGET_LENGTH = 768  # Lunghezza massima sequenza target (verifica se sufficiente)
BATCH_SIZE = 1           # Riduci se hai errori Out-of-Memory (OOM) sulla GPU
LEARNING_RATE = 4e-5     # Learning rate tipico per fine-tuning
NUM_EPOCHS = 5           # Numero di epoche di addestramento
NUM_WORKERS = 0          # !!! IMPOSTA A 0 PER INIZIARE (per evitare problemi Windows/Multiprocessing),
                         #     poi prova ad aumentare a 2 o più se tutto funziona

# Lista COMPLETA ed ESATTA dei nomi dei campi usati per creare i tag <s_...>
# Assicurati che l'ordine sia quello desiderato se importante
# Rimuovi duplicati (es. 'proprieta' vs 'proprietà', 'fase' ripetuto)
FIELD_TAGS_LIST = [
    "commessa",
    "proprietà", # O "proprieta" - scegli uno e sii consistente
    "direttore_struttura_progettazione",
    "responsabile_struttura_progettazione_pot_sud",
    "responsabile_tecnico_spp_pot_sud",
    "direttore_servizi_al_patrimonio",
    "responsabile_inteventi_strategici_complessi",
    "direttore_spp",
    "responsabile_potcg",
    "supporto_responsabile_unico_procedimento",
    # "proprieta", # Rimosso duplicato
    "responsabile_fondo",
    "pm",
    "direttore_regionale",
    "responsabile_area_tecnica",
    "responsabile_servizi_tecnici",
    "responsabile_unico_procedimento",
    "direttore_esecuzione_contratto",
    "responsabile_elaborato",
    "responsabile_integrazioni_specialistiche",
    "progettista_architettonico", # Modificato trattino in underscore per coerenza
    "responsabile_disciplina",
    "progettisti",
    "titolo",
    "bene",
    "codice_fabbricati",
    "immobile",
    "fase", # Lasciata una sola occorrenza
    "disciplina",
    "elaborato",
    "scala",
    "data",
    "codice_documento",
    "revisione",
    "descrizione",
    "redatto",
    "verificato",
    "approvato"
]


# --- 3. DEFINIZIONE DELLA CLASSE DATASET ---
class CartiglioDonutDataset(Dataset):
    """Dataset per caricare immagini e stringhe target da un file CSV."""
    def __init__(self, csv_path, image_base_dir, processor, max_length, split="train"):
        self.processor = processor
        self.max_length = max_length
        self.image_base_dir = image_base_dir
        self.split = split
        self.annotations_df = pd.DataFrame() # Inizializza sempre

        try:
            # Legge il file CSV specificando il separatore (IMPORTANTE!)
            self.annotations_df = pd.read_csv(csv_path, sep=';') # Usa ';' o ',' a seconda del tuo file

            print(f"DEBUG ({self.split}): Colonne lette dal CSV: {self.annotations_df.columns.tolist()}")
            print(f"Caricato {len(self.annotations_df)} annotazioni...")

            # Verifica presenza colonne necessarie (dopo aver letto)
            if 'filename' not in self.annotations_df.columns or 'ground_truth_string' not in self.annotations_df.columns:
                 raise ValueError(f"CSV {csv_path} must contain 'filename' and 'ground_truth_string' columns. Found: {self.annotations_df.columns.tolist()}")

            print(f"Caricato con successo {len(self.annotations_df)} annotazioni da {csv_path} per lo split '{split}'.")

        except FileNotFoundError:
            print(f"ERRORE (__init__): File CSV non trovato a '{csv_path}'")
        except ValueError as ve: # Cattura l'errore specifico delle colonne
             print(f"ERRORE (__init__) in '{csv_path}': {ve}")
        except Exception as e:
            print(f"ERRORE (__init__) generico durante la lettura del CSV '{csv_path}': {e}")

        # Stampa Debug Finale (anche se fallisce, df sarà vuoto)
        print(f"DEBUG ({self.split}): self.annotations_df finale. Numero righe: {len(self.annotations_df)}")

    def __len__(self):
        """Restituisce il numero totale di campioni nel dataset."""
        return len(self.annotations_df)

    def __getitem__(self, idx):
        """Recupera un campione (immagine, etichetta tokenizzata)."""
        if not isinstance(idx, int):
             idx = idx.item()

        # Controlla se il DataFrame è vuoto prima di accedere
        if self.annotations_df.empty:
            print(f"ERRORE (__getitem__): Tentativo di accesso a DataFrame vuoto per split {self.split}.")
            return {"pixel_values": None, "labels": None}

        try:
            annotation_row = self.annotations_df.iloc[idx]
            img_filename = annotation_row['filename']
            target_sequence = annotation_row['ground_truth_string']
            if pd.isna(target_sequence): # Gestisce NaN/valori mancanti
                target_sequence = ""
                # print(f"Attenzione: Trovata stringa target vuota/NaN per {img_filename} nello split {self.split} (indice {idx})")
        except IndexError:
            print(f"ERRORE (__getitem__): Indice {idx} fuori dai limiti per lo split {self.split} con {len(self.annotations_df)} righe.")
            return {"pixel_values": None, "labels": None}
        except KeyError as e:
             print(f"ERRORE (__getitem__): Colonna mancante {e} nel DataFrame per lo split {self.split}.")
             return {"pixel_values": None, "labels": None}

        img_path = os.path.join(self.image_base_dir, img_filename)
        try:
            image = Image.open(img_path).convert("RGB")

            # Processa Immagine e Target
            pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)
            decoder_outputs = self.processor.tokenizer(
                target_sequence, add_special_tokens=False,
                max_length=self.max_length, padding="max_length",
                truncation=True, return_tensors="pt",
            )
            input_ids = decoder_outputs.input_ids.squeeze(0)
            labels = input_ids.clone()
            labels[labels == self.processor.tokenizer.pad_token_id] = -100

            return {"pixel_values": pixel_values, "labels": labels}
        except FileNotFoundError:
            print(f"ERRORE (__getitem__): Immagine non trovata a '{img_path}' (Indice {idx}, Split {self.split}).")
            return {"pixel_values": None, "labels": None}
        except Exception as e:
            print(f"ERRORE (__getitem__) durante caricamento/processamento campione {idx} ('{img_filename}', Split {self.split}): {e}")
            return {"pixel_values": None, "labels": None}


# --- 4. DEFINIZIONE COLLATE FUNCTION ---
def donut_collate_fn(batch):
    # Filtra campioni che hanno fallito il caricamento in __getitem__
    valid_batch = [item for item in batch if item is not None and item["pixel_values"] is not None and item["labels"] is not None]
    if not valid_batch:
        print("Warning: Collate function received an entirely empty or invalid batch.")
        return None # Segnala batch vuoto/fallito

    try:
        pixel_values = torch.stack([item["pixel_values"] for item in valid_batch])
        labels = torch.stack([item["labels"] for item in valid_batch])
        return {"pixel_values": pixel_values, "labels": labels}
    except Exception as e:
        print(f"ERROR in collate_fn: {e}. Skipping batch.")
        # Stampa dettagli sugli item per debug, se necessario
        # for i, item in enumerate(valid_batch):
        #     print(f"Item {i} pixel_values shape: {item['pixel_values'].shape if item['pixel_values'] is not None else 'None'}")
        #     print(f"Item {i} labels shape: {item['labels'].shape if item['labels'] is not None else 'None'}")
        return None


# --- !!! INIZIO DEL BLOCCO PRINCIPALE PROTETTO !!! ---
if __name__ == '__main__':

    # --- 5. CARICAMENTO MODELLO, PROCESSORE, TOKEN SPECIALI ---
    print("Caricamento Modello e Processore...")
    try:
        processor = DonutProcessor.from_pretrained(MODEL_NAME)
        model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
    except Exception as e:
        print(f"ERRORE CRITICO: Impossibile caricare modello o processore preaddestrato '{MODEL_NAME}': {e}")
        exit() # Esce se non può caricare il modello base

    device = torch.device("cpu")
    print(f"Forcing device to: {device}")  # Aggiungi questa stampa per conferma
    # Rimuovi o commenta model.to(device) se avevi una GPU,
    # anche se chiamarlo con device='cpu' non dovrebbe dare problemi.
    # Lascia model.to(device) se vuoi che funzioni sia su CPU che GPU
    model.to(device)

    # Aggiunta token speciali
    print("Aggiunta token speciali...")
    new_special_tokens = []
    for field in FIELD_TAGS_LIST: # Usa la lista definita sopra
        new_special_tokens.append(f"<s_{field}>")
        new_special_tokens.append(f"</s_{field}>")
    # Aggiungi altri eventuali token speciali qui
    # new_special_tokens.append("<lb/>")

    try:
        added_tokens = processor.tokenizer.add_special_tokens({"additional_special_tokens": new_special_tokens})
        if added_tokens > 0:
            print(f"Aggiunti {added_tokens} nuovi token speciali al tokenizer.")
            # Ridimensiona embeddings SOLO se sono stati aggiunti token
            model.decoder.resize_token_embeddings(len(processor.tokenizer))
        else:
            print("Nessun nuovo token speciale aggiunto (erano già presenti?).")

        print(f"Dimensione vocabolario finale: {len(processor.tokenizer)}")

        # Configura i token ID speciali nel modello
        model.config.pad_token_id = processor.tokenizer.pad_token_id
        # Trova l'ID del token <s> (start of sequence) per il decoder
        decoder_start_token_id = processor.tokenizer.bos_token_id
        if decoder_start_token_id is None:
             # Alcuni tokenizer usano '<s>' o altri; cerchiamo un candidato comune
             possible_start_tokens = ['<s>', '<|startoftext|>'] # Aggiungi altri se necessario
             for token in possible_start_tokens:
                  t_id = processor.tokenizer.convert_tokens_to_ids(token)
                  if t_id != processor.tokenizer.unk_token_id:
                      decoder_start_token_id = t_id
                      print(f"Usando '{token}' (ID: {decoder_start_token_id}) come decoder_start_token_id.")
                      break
             if decoder_start_token_id is None:
                 # Fallback o errore se non si trova un token di inizio valido
                 decoder_start_token_id = processor.tokenizer.pad_token_id # O solleva un errore
                 print(f"ATTENZIONE: Nessun token BOS trovato, usando PAD ({decoder_start_token_id}) come inizio - POTREBBE NON FUNZIONARE!")

        model.config.decoder_start_token_id = decoder_start_token_id
        model.config.max_length = MAX_TARGET_LENGTH

    except Exception as e:
        print(f"ERRORE durante l'aggiunta di token speciali o la configurazione: {e}")
        exit()


    # --- 6. CREAZIONE ISTANZE DATASET E DATALOADER ---
    print("Creazione Datasets e DataLoaders...")
    # Percorsi specifici
    TRAIN_CSV = os.path.join(ANNOTATIONS_CSV_DIR, TRAIN_CSV_FILENAME)
    VAL_CSV = os.path.join(ANNOTATIONS_CSV_DIR, VAL_CSV_FILENAME)
    TRAIN_IMG_DIR = os.path.join(BASE_DATA_DIR, 'training', 'images')
    VAL_IMG_DIR = os.path.join(BASE_DATA_DIR, 'validation', 'images')

    # Creazione Datasets
    train_dataset = CartiglioDonutDataset(
        csv_path=TRAIN_CSV, image_base_dir=TRAIN_IMG_DIR, processor=processor,
        max_length=MAX_TARGET_LENGTH, split="train" )
    val_dataset = CartiglioDonutDataset(
        csv_path=VAL_CSV, image_base_dir=VAL_IMG_DIR, processor=processor,
        max_length=MAX_TARGET_LENGTH, split="validation" )

    # Verifica che i dataset non siano vuoti prima di creare i DataLoader
    if len(train_dataset) == 0:
        print("ERRORE CRITICO: Il dataset di training è vuoto. Controllare i log precedenti.")
        exit()
    if len(val_dataset) == 0:
         print("ERRORE CRITICO: Il dataset di validazione è vuoto. Controllare i log precedenti.")
         exit()


    # Creazione DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=donut_collate_fn, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=donut_collate_fn, num_workers=NUM_WORKERS)
    print(f"Dataloader pronti. N. batch training: {len(train_loader)}, N. batch validation: {len(val_loader)}")


    # --- 7. DEFINIZIONE OTTIMIZZATORE ---
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- 8. CICLO DI ADDESTRAMENTO E VALIDAZIONE ---
    print("\n--- Inizio Addestramento ---")
    # Variabili per tracciare la migliore performance (esempio: basato su val_loss)
    best_val_loss = float('inf')

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()

        # --- FASE DI TRAINING ---
        model.train()
        train_loss = 0.0
        processed_train_batches = 0

        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        print("Training...")
        # train_iterator = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]", leave=False)
        # for batch in train_iterator:
        for batch_idx, batch in enumerate(train_loader):
            if batch is None:
                print(f"Warning: Skipping None training batch {batch_idx+1}/{len(train_loader)}.")
                continue

            try:
                pixel_values = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)

                optimizer.zero_grad()
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss

                if loss is None or torch.isnan(loss):
                    print(f"Warning: Loss is None or NaN for training batch {batch_idx+1}. Skipping update.")
                    continue

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                processed_train_batches += 1

                # Stampa loss ogni tot batch (opzionale)
                # if (batch_idx + 1) % 10 == 0:
                #    print(f"  Batch {batch_idx+1}/{len(train_loader)} - Current Avg Loss: {train_loss / processed_train_batches:.4f}")

                # if isinstance(train_iterator, tqdm):
                #    train_iterator.set_postfix({'loss': train_loss / processed_train_batches})

            except Exception as e:
                print(f"ERRORE durante il training batch {batch_idx+1}: {e}")
                # Considera se continuare o fermare l'addestramento in caso di errore grave

        avg_train_loss = train_loss / processed_train_batches if processed_train_batches > 0 else 0
        print(f"Epoch {epoch+1} - Average Training Loss: {avg_train_loss:.4f}")

        # --- FASE DI VALIDAZIONE ---
        model.eval()
        val_loss = 0.0
        processed_val_batches = 0
        # Liste per metriche (DA IMPLEMENTARE)
        # all_predictions = []
        # all_references = []

        print("Validating...")
        with torch.no_grad():
            # val_iterator = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]", leave=False)
            # for batch in val_iterator:
            for batch_idx, batch in enumerate(val_loader):
                if batch is None:
                    print(f"Warning: Skipping None validation batch {batch_idx+1}/{len(val_loader)}.")
                    continue

                try:
                    pixel_values = batch["pixel_values"].to(device)
                    labels = batch["labels"].to(device)

                    # Calcolo Loss di Validazione
                    outputs = model(pixel_values=pixel_values, labels=labels)
                    loss = outputs.loss
                    if loss is not None and not torch.isnan(loss):
                        val_loss += loss.item()
                        processed_val_batches += 1
                    else:
                        print(f"Warning: Loss is None or NaN for validation batch {batch_idx+1}.")

                    # --- SEZIONE GENERAZIONE E METRICHE (DA IMPLEMENTARE) ---
                    # ... (codice per model.generate, processor.batch_decode, recupero reference, calcolo metriche) ...
                    # --- FINE SEZIONE DA IMPLEMENTARE ---

                except Exception as e:
                    print(f"ERRORE durante la validazione batch {batch_idx+1}: {e}")


        avg_val_loss = val_loss / processed_val_batches if processed_val_batches > 0 else float('inf') # Usa inf se non ci sono batch validi
        print(f"Epoch {epoch+1} - Average Validation Loss: {avg_val_loss:.4f}")

        # --- Stampa Metriche Reali (DA IMPLEMENTARE) ---
        # ... (codice per stampare F1, EM, etc.) ...

        # Salva il modello migliore basato sulla validation loss (esempio semplice)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = f'donut_best_model_epoch_{epoch+1}_valloss_{avg_val_loss:.4f}.pth'
            try:
                torch.save(model.state_dict(), save_path)
                print(f"Saved best model checkpoint (Val Loss) to {save_path}")
            except Exception as e:
                print(f"ERRORE durante il salvataggio del modello: {e}")


        # Stampa durata epoca
        epoch_duration = time.time() - start_time
        print(f"Epoch {epoch+1} Duration: {epoch_duration:.2f} seconds")
        print("-" * 50) # Separatore tra epoche

    # --- 9. FINE ADDESTRAMENTO ---
    print("\n--- Addestramento Terminato! ---")
    print(f"Miglior Validation Loss ottenuta: {best_val_loss:.4f}")
    # ... (Eventuale codice per caricare il modello migliore e testarlo) ...

# --- FINE DEL BLOCCO if __name__ == '__main__': ---