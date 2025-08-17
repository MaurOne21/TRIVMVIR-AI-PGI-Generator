# Importa le librerie necessarie
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector
from PIL import Image  # Pillow per caricare l'immagine e ottenere le dimensioni
import os
import tkinter as tk  # Per la finestra di dialogo 'Apri File'
from tkinter import filedialog

# --- Variabili Globali ---
selected_coords = {'x1': None, 'y1': None, 'x2': None, 'y2': None}
img_dimensions = {'W': None, 'H': None}

# --- Funzione Callback per RectangleSelector ---
def line_select_callback(eclick, erelease):
    """
    Questa funzione viene chiamata automaticamente ogni volta che l'utente
    completa o modifica la selezione del rettangolo sull'immagine.
    """
    x1, y1 = int(eclick.xdata), int(eclick.ydata)
    x2, y2 = int(erelease.xdata), int(erelease.ydata)

    # Assicura che (x1, y1) sia sempre l'angolo in alto a sinistra
    selected_coords['x1'] = min(x1, x2)
    selected_coords['y1'] = min(y1, y2)
    selected_coords['x2'] = max(x1, x2)
    selected_coords['y2'] = max(y1, y2)

    print(f"\nSelezione aggiornata (coordinate pixel):")
    print(f"  X1 (sinistra): {selected_coords['x1']}")
    print(f"  Y1 (alto):     {selected_coords['y1']}")
    print(f"  X2 (destra):   {selected_coords['x2']}")
    print(f"  Y2 (basso):    {selected_coords['y2']}")

# --- Funzione per Attivare/Disattivare il Selettore ---
def toggle_selector(event):
    """ Permette di attivare/disattivare il selettore con i tasti 'a' e 'q'. """
    if event.key in ['Q', 'q']:
        if hasattr(toggle_selector, 'RS') and toggle_selector.RS.active: # Aggiunto controllo hasattr
            print('RectangleSelector disattivato.')
            toggle_selector.RS.set_active(False)
    if event.key in ['A', 'a']:
        if hasattr(toggle_selector, 'RS') and not toggle_selector.RS.active: # Aggiunto controllo hasattr
            print('RectangleSelector attivato.')
            toggle_selector.RS.set_active(True)

# --- Funzione Principale per l'Analisi di un'Immagine ---
def select_area_on_image(image_path):
    """
    Carica un'immagine, la mostra, permette la selezione di un'area,
    e stampa le coordinate finali (pixel e relative) alla chiusura della finestra.
    Restituisce True se la selezione è avvenuta, False altrimenti.
    """
    global selected_coords, img_dimensions

    selected_coords = {'x1': None, 'y1': None, 'x2': None, 'y2': None}

    # --- Caricamento Immagine ---
    try:
        with Image.open(image_path) as img_pil:
            img_dimensions['W'], img_dimensions['H'] = img_pil.size
        img_array = plt.imread(image_path)
    except FileNotFoundError:
        print(f"Errore: Immagine non trovata a '{image_path}'")
        return False
    except Exception as e:
        print(f"Errore durante l'apertura o lettura dell'immagine: {e}")
        return False

    # --- Visualizzazione e Selezione ---
    print("-" * 50)
    print(f"Analisi immagine: {os.path.basename(image_path)}")
    print(f"Dimensioni (Larghezza x Altezza): {img_dimensions['W']} x {img_dimensions['H']} pixel")
    print("\nIstruzioni:")
    print("1. Nella finestra dell'immagine che si aprirà:")
    print("   Clicca e trascina con il mouse per disegnare un rettangolo attorno al cartiglio.")
    print("2. Puoi aggiustare il rettangolo trascinando i bordi o gli angoli.")
    print("3. Premi 'q' per disattivare/riattivare il selettore (utile per zoom/pan).")
    print("4. Premi 'a' per riattivare il selettore.")
    print("5. Una volta soddisfatto della selezione, CHIUDI la finestra dell'immagine.")
    print("   Le coordinate finali verranno stampate qui nella console di PyCharm.")

    fig, current_ax = plt.subplots()
    plt.title(f"Seleziona il cartiglio su: {os.path.basename(image_path)}\nChiudi questa finestra per confermare.")
    current_ax.imshow(img_array)

    # --- CORREZIONE QUI ---
    # Crea l'oggetto RectangleSelector (SENZA drawtype)
    toggle_selector.RS = RectangleSelector(current_ax, line_select_callback,
                                           useblit=True, # drawtype='box' è stato rimosso
                                           button=[1], minspanx=5, minspany=5,
                                           spancoords='pixels', interactive=True)
    # ---------------------

    plt.connect('key_press_event', toggle_selector)
    plt.show()

    # --- Dopo la chiusura della finestra ---
    if selected_coords['x1'] is not None:
        print("\n--- Risultati Finali per l'Immagine (dopo chiusura finestra) ---")
        print("Coordinate Pixel Assolute:")
        print(f"  X1 = {selected_coords['x1']}")
        print(f"  Y1 = {selected_coords['y1']}")
        print(f"  X2 = {selected_coords['x2']}")
        print(f"  Y2 = {selected_coords['y2']}")

        rel_x1 = selected_coords['x1'] / img_dimensions['W']
        rel_y1 = selected_coords['y1'] / img_dimensions['H']
        rel_x2 = selected_coords['x2'] / img_dimensions['W']
        rel_y2 = selected_coords['y2'] / img_dimensions['H']

        print("\nCoordinate Relative (Decimali tra 0 e 1):")
        print(f"  !!!! ANNOTA QUESTI VALORI !!!!")
        print(f"  Crop_X1_rel = {rel_x1:.4f}")
        print(f"  Crop_Y1_rel = {rel_y1:.4f}")
        print(f"  Crop_X2_rel = {rel_x2:.4f}")
        print(f"  Crop_Y2_rel = {rel_y2:.4f}")
        print("-" * 50)
        return True
    else:
        print("\nNessuna area selezionata prima di chiudere la finestra.")
        print("-" * 50)
        return False

# --- Blocco di Esecuzione Principale ---
if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()

    while True:
        print("Seleziona un file immagine PNG dal tuo dataset Demanio...")
        image_path = filedialog.askopenfilename(
            title="Seleziona un'immagine di esempio (PNG)",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
        )

        if not image_path:
            print("Nessun file selezionato. Uscita dallo script.")
            break

        select_area_on_image(image_path)

        another = input("Vuoi analizzare un'altra immagine? (s/n): ").strip().lower()
        if another != 's':
            break

    print("\nScript per trovare le coordinate terminato.")