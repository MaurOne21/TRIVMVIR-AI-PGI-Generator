import os
import glob
import random # <-- Libreria per la casualità
import shutil # <-- Libreria per operazioni sui file (spostare, copiare)

# --- Parametri (AGGIORNA QUESTI) ---
# 1. Cartella dove si trovano i tuoi 248 PNG PULITI
source_dir = "C:/Users/night/OneDrive/Desktop/DB_Cartigli/cartigli_approvati" # <-- Alternativa valida

# 2. Cartella base dove creare la struttura train/val/test
base_target_dir = "dataset_demanio_final" # Puoi chiamarla come preferisci

# 3. Percentuali di suddivisione
train_split = 0.70 # 70% per training
val_split = 0.15  # 15% per validation
test_split = 0.15 # 15% per test (assicurati che la somma sia 1.0)

# --- Logica ---

# PASSO 1: Trova tutti i file immagine sorgente
all_images = glob.glob(os.path.join(source_dir, '*.png'))
num_total_images = len(all_images)

if num_total_images == 0:
    print(f"Errore: Nessun file PNG trovato in {source_dir}")
    exit()
else:
    print(f"Trovati {num_total_images} file immagine puliti.")

# PASSO 2: Mescolare la lista dei file (RANDOMIZZAZIONE)
random.seed(42) # Imposta un "seme" per la casualità. Usando lo stesso seme (es. 42),
                # otterrai SEMPRE la stessa suddivisione "casuale" se riesegui lo script.
                # Utile per la riproducibilità. Se vuoi una suddivisione diversa ogni volta,
                # commenta o rimuovi questa riga.
random.shuffle(all_images) # Questa è la funzione chiave! Mescola la lista 'all_images'
                           # modificandola direttamente (in-place). Ora i file sono in ordine casuale.

# PASSO 3: Calcolare quanti file per ogni set
num_train = int(num_total_images * train_split)
num_val = int(num_total_images * val_split)
num_test = num_total_images - num_train - num_val # Il resto va nel test

print(f"Suddivisione calcolata: Training={num_train}, Validation={num_val}, Test={num_test}")
# Esempio con 248 immagini: Train=174, Val=37, Test=37

# PASSO 4: Definire e creare le cartelle di destinazione
train_img_dir = os.path.join(base_target_dir, 'training', 'images')
train_lbl_dir = os.path.join(base_target_dir, 'training', 'labels') # Crea anche le cartelle labels
val_img_dir = os.path.join(base_target_dir, 'validation', 'images')
val_lbl_dir = os.path.join(base_target_dir, 'validation', 'labels')
test_img_dir = os.path.join(base_target_dir, 'test', 'images')
test_lbl_dir = os.path.join(base_target_dir, 'test', 'labels')

# Crea tutte le cartelle necessarie, incluse quelle intermedie.
# 'exist_ok=True' evita errori se le cartelle esistono già.
os.makedirs(train_img_dir, exist_ok=True)
os.makedirs(train_lbl_dir, exist_ok=True)
os.makedirs(val_img_dir, exist_ok=True)
os.makedirs(val_lbl_dir, exist_ok=True)
os.makedirs(test_img_dir, exist_ok=True)
os.makedirs(test_lbl_dir, exist_ok=True)

# PASSO 5: Definire una funzione helper per spostare i file
def move_files(file_list, dest_dir):
    """Sposta una lista di file nella directory di destinazione."""
    moved_count = 0
    print(f"  Spostamento in {os.path.basename(os.path.dirname(dest_dir))}/{os.path.basename(dest_dir)}...")
    for file_path in file_list:
        try:
            # Prende solo il nome del file (es. 'img1.png') dal percorso completo
            base_name = os.path.basename(file_path)
            # Crea il percorso completo di destinazione
            dest_path = os.path.join(dest_dir, base_name)
            # Usa shutil.move per spostare il file. 'move' è come fare taglia-incolla.
            # Se volessi copiare invece di spostare, useresti shutil.copy2(file_path, dest_path)
            shutil.move(file_path, dest_path)
            moved_count += 1
        except Exception as e:
            print(f"    Errore durante lo spostamento di {os.path.basename(file_path)}: {e}")
    print(f"    Spostati {moved_count}/{len(file_list)} file.")
    return moved_count

# PASSO 6: Dividere la lista mescolata e spostare i file
print("\nInizio spostamento file nelle cartelle di destinazione...")

# Prende le fette della lista *già mescolata*
train_files = all_images[:num_train]         # Dall'inizio fino a num_train (escluso)
val_files = all_images[num_train:num_train + num_val] # Da num_train fino a num_train+num_val (escluso)
test_files = all_images[num_train + num_val:] # Da num_train+num_val fino alla fine

# Chiama la funzione per spostare ogni gruppo di file
moved_train = move_files(train_files, train_img_dir)
moved_val = move_files(val_files, val_img_dir)
moved_test = move_files(test_files, test_img_dir)

# PASSO 7: Riepilogo e Verifica
print("\n--- Suddivisione Completata ---")
print(f"File totali: {num_total_images}")
print(f"File spostati in training/images: {moved_train} (previsti {num_train})")
print(f"File spostati in validation/images: {moved_val} (previsti {num_val})")
print(f"File spostati in test/images: {moved_test} (previsti {num_test})")
print(f"Struttura dati creata in: {base_target_dir}")

# Verifica finale: la cartella sorgente dovrebbe essere vuota
remaining_files = glob.glob(os.path.join(source_dir, '*.png'))
if not remaining_files:
    print("Verifica: La cartella sorgente è correttamente vuota.")
else:
    # Questo non dovrebbe succedere se tutto è andato bene
    print(f"ATTENZIONE: {len(remaining_files)} file sono rimasti inspiegabilmente nella cartella sorgente!")