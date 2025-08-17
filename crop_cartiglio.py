from PIL import Image
import os
import glob

# --- NUOVA RIGA: Aumenta il limite di pixel per Pillow ---
Image.MAX_IMAGE_PIXELS = None # Impostalo a None per disabilitare il limite (o a un numero molto grande, es. 500000000)
# --------------------------------------------------------

# --- !!! MODIFICA QUESTI PARAMETRI !!! ---
# (Il resto dei tuoi parametri qui...)
Crop_X1_rel = 0.745
Crop_Y1_rel = 0.495
Crop_X2_rel = 1.0
Crop_Y2_rel = 1.0
input_dir = r"C:\Users\night\OneDrive\Desktop\DB_Cartigli\input" # Usa 'r' o '/'
output_dir = r"C:\Users\night\OneDrive\Desktop\DB_Cartigli\output" # Usa 'r' o '/'
# ... (resto dello script come prima) ...

# Assicurati che la cartella di output esista
os.makedirs(output_dir, exist_ok=True)

# Trova tutte le immagini PNG nella cartella di input e sottocartelle (ricorsivo)
image_files = glob.glob(os.path.join(input_dir, '**/*.png'), recursive=True)

if not image_files:
    print(f"ATTENZIONE: Nessun file .png trovato in: {input_dir}")
    print("Controlla che il percorso 'input_dir' sia corretto.")
else:
    print(f"Trovati {len(image_files)} file PNG. Inizio processo di ritaglio...")
    # ... (il resto del tuo script rimane invariato) ...
    processed_count = 0
    error_count = 0

    for img_path in image_files:
        try:
            # Costruisci il percorso di output mantenendo la struttura delle cartelle (se ricorsivo)
            # o semplicemente il nome base
            relative_path = os.path.relpath(img_path, input_dir)
            output_path = os.path.join(output_dir, relative_path)

            # Assicurati che la sottocartella di output esista (se necessario)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            with Image.open(img_path) as img:
                W_img, H_img = img.size

                # --- Gestione A4 (Esempio Semplice - Da Adattare!) ---
                # Potresti aggiungere qui una logica per rilevare gli A4, ad es. dalle dimensioni
                # approx_a4_width_px = 2480 # Esempio per 300 DPI
                # approx_a4_height_px = 3508
                # is_a4 = (0.9 * approx_a4_width_px < W_img < 1.1 * approx_a4_width_px) and \
                #         (0.9 * approx_a4_height_px < H_img < 1.1 * approx_a4_height_px)
                #
                # if is_a4:
                #     # Applica coordinate diverse o salta il ritaglio
                #     print(f"File {os.path.basename(img_path)} rilevato come A4, gestione speciale...")
                #     # Esempio: usa le coordinate specifiche per A4
                #     current_crop_x1_rel = 0.006
                #     current_crop_y1_rel = 0.006
                #     current_crop_x2_rel = 0.998 # Arrotondato da 0.9972
                #     current_crop_y2_rel = 1.0   # Arrotondato da 0.9991
                # else:
                #     # Usa le coordinate standard per gli altri formati
                #     current_crop_x1_rel = Crop_X1_rel
                #     current_crop_y1_rel = Crop_Y1_rel
                #     current_crop_x2_rel = Crop_X2_rel
                #     current_crop_y2_rel = Crop_Y2_rel
                # ------------------------------------------------------

                # Per ora, usiamo le stesse coordinate per tutti:
                current_crop_x1_rel = Crop_X1_rel
                current_crop_y1_rel = Crop_Y1_rel
                current_crop_x2_rel = Crop_X2_rel
                current_crop_y2_rel = Crop_Y2_rel

                # Calcola coordinate assolute in pixel per questa immagine
                crop_x1_px = int(W_img * current_crop_x1_rel)
                crop_y1_px = int(H_img * current_crop_y1_rel)
                # Per x2 e y2, assicurati di non eccedere le dimensioni dell'immagine
                crop_x2_px = min(int(W_img * current_crop_x2_rel), W_img)
                crop_y2_px = min(int(H_img * current_crop_y2_rel), H_img)

                # Definisci il box di ritaglio (left, upper, right, lower)
                # Assicurati che x1 < x2 e y1 < y2
                if crop_x1_px >= crop_x2_px or crop_y1_px >= crop_y2_px:
                   print(f" ATTENZIONE: Coordinate di ritaglio non valide per {os.path.basename(img_path)} - Calcolate: ({crop_x1_px},{crop_y1_px}) a ({crop_x2_px},{crop_y2_px}). File saltato.")
                   error_count += 1
                   continue # Salta al prossimo file

                crop_box = (crop_x1_px, crop_y1_px, crop_x2_px, crop_y2_px)

                # Esegui il ritaglio
                cartiglio_ritagliato = img.crop(crop_box)

                # Salva il risultato
                cartiglio_ritagliato.save(output_path)
                processed_count += 1
                # Stampa un progresso ogni tanto (es. ogni 50 file)
                if processed_count % 50 == 0:
                    print(f"  Elaborati {processed_count}/{len(image_files)} file...")

        except Exception as e:
            print(f"ERRORE durante l'elaborazione di {img_path}: {e}")
            error_count += 1

    print("\n--- Processo di Ritaglio Completato ---")
    print(f"Immagini processate con successo: {processed_count}")
    print(f"Immagini con errori o saltate: {error_count}")
    print(f"I cartigli ritagliati si trovano in: {output_dir}")

    if error_count > 0:
        print("ATTENZIONE: Ci sono stati errori. Controlla l'output della console per i dettagli.")

    if len(image_files) > 0 and processed_count == 0 and error_count == 0:
         print("ATTENZIONE: Sembra che nessun file sia stato processato. Controlla i percorsi e i permessi.")