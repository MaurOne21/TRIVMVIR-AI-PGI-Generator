import os
import glob
import csv

# --- CONFIGURAZIONE (Modifica questi valori) ---

# 1. Cartella base dove si trovano le cartelle train/val/test
BASE_DATA_DIR = "dataset_demanio_final"

# 2. Cartella dove salvare i file CSV di annotazione generati
OUTPUT_CSV_DIR = "annotations_csv_template" # Crea una cartella apposita
os.makedirs(OUTPUT_CSV_DIR, exist_ok=True) # Crea la cartella se non esiste

# 3. Definisci TUTTI i possibili campi IN ORDINE FISSO per la stringa target
#    Usa i nomi canonici che hai deciso (es. 'responsabile_procedimento' invece di 'rup')
#    Assicurati che includa il campo che corrisponde al nome file!
FIELD_ORDER = [
    "commessa",
    "proprietà",
    "direttore_struttura_progettazione",
    "responsabile_struttura_progettazione_pot_sud",
    "responsabile_tecnico_spp_pot_sud",
    "direttore_servizi_al_patrimonio",
    "responsabile_inteventi_strategici_complessi",
    "direttore_spp",
    "responsabile_potcg",
    "supporto_responsabile_unico_procedimento",
    "proprieta",
    "responsabile_fondo",
    "pm",
    "direttore_regionale",
    "responsabile_area_tecnica",
    "responsabile_servizi_tecnici",
    "responsabile_unico_procedimento",
    "direttore_esecuzione_contratto",
    "responsabile_elaborato",
    "responsabile_integrazioni_specialistiche",
    "progettista-architettonico",
    "responsabile_disciplina",
    "progettisti",
    "titolo",
    "bene",
    "codice_fabbricati",
    "immobile",
    "fase",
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

# 4. Specifica quale nome di campo nell'elenco FIELD_ORDER corrisponde
#    all'informazione contenuta nel nome del file PNG.
FILENAME_FIELD = "codice_documento"

# --- FINE CONFIGURAZIONE ---


# --- Funzione per creare un file CSV di annotazioni pre-compilato ---
def create_prefilled_annotation_csv(image_split_dir, csv_output_path, field_order, filename_field):
    """
    Legge i PNG da image_split_dir, estrae il valore per filename_field dal nome file,
    e crea un CSV in csv_output_path con la ground_truth_string parzialmente compilata.
    """
    print(f"\nProcessing images in: {image_split_dir}")
    print(f"Creating pre-filled annotation file: {csv_output_path}")

    # Trova tutti i file PNG nella cartella delle immagini dello split corrente
    image_files = glob.glob(os.path.join(image_split_dir, '*.png'))

    if not image_files:
        print("  WARNING: No PNG files found in this directory.")
        return 0 # Non fare nulla se non ci sono immagini

    # Verifica che il campo filename_field sia presente in field_order
    if filename_field not in field_order:
        print(f"  ERROR: The field specified in FILENAME_FIELD ('{filename_field}') "
              f"was not found in the FIELD_ORDER list. Please check configuration.")
        return -1 # Indica un errore di configurazione

    # Apre il file CSV per la scrittura
    try:
        with open(csv_output_path, 'w', newline='', encoding='utf-8') as csvfile:
            # Configura il writer CSV. QUOTE_MINIMAL mette le virgolette solo se necessario
            # (es. se un valore contenesse una virgola, cosa improbabile qui ma buona pratica).
            csvwriter = csv.writer(csvfile, quoting=csv.QUOTE_MINIMAL)

            # Scrive la riga di intestazione
            csvwriter.writerow(['filename', 'ground_truth_string'])

            processed_count = 0
            # Itera su ogni percorso di immagine trovato
            for img_path in image_files:
                # Estrae solo il nome del file (es. "TAV01.png")
                filename = os.path.basename(img_path)

                # Estrae il valore dal nome file (rimuovendo l'estensione .png)
                # ASSUNZIONE: il nome base del file è ESATTAMENTE il valore del campo.
                # Se devi fare manipolazioni più complesse (es. rimuovere prefissi/suffissi),
                # dovrai modificare questa riga.
                value_from_filename = os.path.splitext(filename)[0]

                # Costruisce la stringa target parzialmente compilata
                target_parts = []
                for field in field_order:
                    start_tag = f"<s_{field}>"
                    end_tag = f"</s_{field}>"
                    value = "" # Valore di default è vuoto

                    # Se il campo corrente è quello da estrarre dal nome file...
                    if field == filename_field:
                        value = value_from_filename # ...usa il valore estratto

                    # Aggiunge la coppia di tag con il valore (vuoto o estratto)
                    target_parts.append(f"{start_tag}{value}{end_tag}")

                # Unisce tutte le parti per formare la stringa finale
                ground_truth_string = "".join(target_parts)

                # Scrive la riga nel file CSV: [nome_file.png, stringa_target_parziale]
                csvwriter.writerow([filename, ground_truth_string])
                processed_count += 1

            print(f"  Successfully created {processed_count} pre-filled annotation rows.")
            return processed_count

    except IOError as e:
        print(f"  ERROR: Could not write to CSV file {csv_output_path}: {e}")
        return -1
    except Exception as e:
         print(f"  ERROR: An unexpected error occurred: {e}")
         return -1

# --- Esecuzione Principale ---
print("Starting generation of pre-filled annotation CSV files...")

# Definisci i percorsi delle cartelle immagini per ogni split
train_img_dir = os.path.join(BASE_DATA_DIR, 'training', 'images')
val_img_dir = os.path.join(BASE_DATA_DIR, 'validation', 'images')
test_img_dir = os.path.join(BASE_DATA_DIR, 'test', 'images')

# Definisci i nomi dei file CSV di output
train_csv_path = os.path.join(OUTPUT_CSV_DIR, 'train_annotations_template.csv')
val_csv_path = os.path.join(OUTPUT_CSV_DIR, 'val_annotations_template.csv')
test_csv_path = os.path.join(OUTPUT_CSV_DIR, 'test_annotations_template.csv')

# Chiama la funzione per creare il CSV per ogni split
results = []
results.append(create_prefilled_annotation_csv(train_img_dir, train_csv_path, FIELD_ORDER, FILENAME_FIELD))
results.append(create_prefilled_annotation_csv(val_img_dir, val_csv_path, FIELD_ORDER, FILENAME_FIELD))
results.append(create_prefilled_annotation_csv(test_img_dir, test_csv_path, FIELD_ORDER, FILENAME_FIELD))

print("\n--- Generation Complete ---")

if all(r >= 0 for r in results): # Controlla se non ci sono stati errori (-1)
    print(f"Pre-filled annotation CSV files saved in: {OUTPUT_CSV_DIR}")
    print("\nNEXT STEPS:")
    print("1. Open each CSV file (e.g., train_annotations_template.csv) in a spreadsheet program (Excel, Google Sheets, etc.).")
    print("2. For each row, look at the corresponding image file.")
    print("3. Manually fill in the **empty values** within the 'ground_truth_string' column based on the image content.")
    print("   (e.g., fill the value between <s_commessa> and </s_commessa>, <s_revisione> and </s_revisione>, etc.)")
    print("4. Ensure you maintain the exact tag structure and save the files as CSV with UTF-8 encoding.")
else:
    print("ERROR: There were errors during CSV generation. Please check the output above.")