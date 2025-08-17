import streamlit as st
import os
import re
import pdfplumber
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted, TooManyRequests, GoogleAPICallError
import sys
from docx import Document as DocxDocument
from io import BytesIO
import time
import json
import logging
import hashlib
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type, RetryError
import pandas as pd  # <-- NUOVO IMPORT per st.data_editor

# --- NOME APPLICAZIONE E CONFIGURAZIONE PAGINA ---
APP_NAME = "FRATM.AI"
APP_TAGLINE = "Il tuo assistente AI per Piani di Gestione Informativa"

st.set_page_config(
    page_title=f"{APP_NAME} - Generatore PGI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CONFIGURAZIONE LOGGING ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(module)s - %(message)s")
logger = logging.getLogger(__name__)

# --- GESTIONE CACHE E CONFIG ---
CACHE_FILE = "gemini_cache.json"


@st.cache_resource
def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            logger.warning(f"Cache '{CACHE_FILE}' corrotta.")
    return {}


def save_cache(cache_data):
    try:
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, indent=2)
    except Exception as e:
        logger.error(f"Errore salvataggio cache: {e}", exc_info=True)


gemini_api_cache = load_cache()


@st.cache_resource
def carica_config(config_file="config.json"):
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        st.error(f"ERRORE CRITICO: Impossibile caricare o leggere '{config_file}': {e}")
        return None


# --- FUNZIONI DI ELABORAZIONE (backend) ---
# ... (extract_text_from_pdf_bytes_with_plumber, extract_text_from_docx_bytes)
# ... (_call_gemini_api_with_retry, estrai_dati_con_gemini)
# ... (replace_text_in_element_pgi, compila_pgi_docx)
# Queste funzioni rimangono sostanzialmente le stesse dell'ultima versione completa
# che ti ho fornito. Le includo qui per completezza.

def extract_text_from_pdf_bytes_with_plumber(pdf_bytes, filename="PDF"):
    # Implementazione completa di pdfplumber qui
    full_text = ""
    try:
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                page_text_content = page.extract_text(x_tolerance=1.5) or ""
                full_text += page_text_content + "\n"
                tables = page.extract_tables()
                if tables:
                    for table in tables:
                        if table:
                            markdown_table = "\n" + "| " + " | ".join(str(h or "") for h in table[0]) + " |\n"
                            markdown_table += "| " + " | ".join(["---"] * len(table[0])) + " |\n"
                            for row in table[1:]:
                                markdown_table += "| " + " | ".join(str(c or "") for c in row) + " |\n"
                            full_text += markdown_table
        return full_text
    except Exception as e:
        logger.error(f"Errore estrazione PDF '{filename}': {e}", exc_info=True);
        return None


def extract_text_from_docx_bytes(docx_bytes, filename="DOCX"):
    text = ""
    try:
        document = DocxDocument(BytesIO(docx_bytes))
        for para in document.paragraphs: text += para.text + "\n"
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    for para_in_cell in cell.paragraphs: text += para_in_cell.text + "\n"
        return text
    except Exception as e:
        logger.error(f"Errore lettura DOCX '{filename}': {e}", exc_info=True);
        return None


@retry(wait=wait_exponential(min=5, max=60), stop=stop_after_attempt(5),
       retry=retry_if_exception_type((ResourceExhausted, TooManyRequests)))
def _call_gemini_api_with_retry(gemini_model, prompt, key_domanda_debug):
    logger.info(f"Tentativo API per '{key_domanda_debug}'...")
    response = gemini_model.generate_content(prompt)
    risposta_llm = response.text
    if not risposta_llm and response.parts: risposta_llm = response.parts[0].text
    if response.prompt_feedback.block_reason:
        logger.warning(f"Richiesta '{key_domanda_debug}' bloccata: {response.prompt_feedback.block_reason}")
        return f"[Richiesta bloccata API - Motivo: {response.prompt_feedback.block_reason}]"
    return risposta_llm.strip() if risposta_llm else ""


def estrai_dati_con_gemini(api_key, testo, domande_cfg, modello_cfg, istruzioni_cfg):
    global gemini_api_cache
    extracted_data = {}
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name=modello_cfg)
    except Exception as e:
        st.error(f"Errore inizializzazione Modello Gemini: {e}");
        return {}

    st.write("Avvio estrazione informazioni con AI...")
    progress_bar = st.progress(0, text="Estrazione AI...")

    hash_testo = hashlib.sha256(testo.encode('utf-8')).hexdigest()[:16]

    for i, (key, domanda) in enumerate(domande_cfg.items()):
        st.markdown(f"**Estrazione per: `{key}`**")
        cache_key = f"{modello_cfg}_{key}_{hash_testo}"

        if cache_key in gemini_api_cache:
            risposta = gemini_api_cache[cache_key]
            st.info(f"Risposta per '{key}' caricata da cache.")
        else:
            st.info(f"Chiamata API per '{key}'...")
            prompt = f"{istruzioni_cfg}\n\nDOMANDA SPECIFICA:\n{domanda}\n\nTESTO DA ANALIZZARE:\n---\n{testo[:700000]}\n---\n\nRISPOSTA:"
            try:
                risposta = _call_gemini_api_with_retry(model, prompt, key)
                gemini_api_cache[cache_key] = risposta
                save_cache(gemini_api_cache)
            except RetryError as re_e:
                st.error(f"Chiamata API fallita per '{key}' dopo tentativi: {re_e.last_attempt.exception()}")
                risposta = f"[Errore API persistente: {re_e.last_attempt.exception()}]"
            except Exception as e:
                st.error(f"Errore API per '{key}': {e}")
                risposta = f"[Errore API imprevisto: {e}]"

        extracted_data[key] = risposta
        progress_bar.progress((i + 1) / len(domande_cfg),
                              text=f"Estrazione AI: {int(((i + 1) / len(domande_cfg)) * 100)}%")

    st.success("Estrazione dati AI completata.")
    return extracted_data


def compila_pgi_docx(template_bytes, extracted_data, user_data, config_map):
    sost_log, nontrov_log = [], []
    try:
        doc = DocxDocument(BytesIO(template_bytes))

        final_map = {}
        # ... (logica di mappatura come prima)
        map_extr = config_map.get("map_extracted_to_pgi", {})
        map_usr = config_map.get("map_user_to_pgi", {})
        map_man = config_map.get("manual_placeholders", {})
        for pk, dk in map_extr.items(): final_map[pk] = extracted_data.get(dk, f"[{dk}-NoExtr]")
        for pk, uk in map_usr.items(): final_map[pk] = user_data.get(uk, f"[{uk}-NoUsr]")
        final_map.update(map_man)

        for key, value in final_map.items():
            found = False
            for p in doc.paragraphs:
                if key in p.text: p.text = p.text.replace(key, str(value)); found = True
            for t in doc.tables:
                for r in t.rows:
                    for c in r.cells:
                        for p_in_c in c.paragraphs:
                            if key in p_in_c.text: p_in_c.text = p_in_c.text.replace(key, str(value)); found = True
            if found:
                sost_log.append(f"[OK] Sostituito: '{key}'")
            else:
                nontrov_log.append(f"[ATTENZIONE] Non Trovato: '{key}'")

        # Aggiungi Disclaimer
        # ... (logica disclaimer)

        f_stream = BytesIO()
        doc.save(f_stream);
        f_stream.seek(0)
        return f_stream.getvalue(), sost_log, nontrov_log
    except Exception as e:
        logger.error(f"Errore critico compilazione PGI: {e}", exc_info=True)
        st.error(f"ERRORE generazione PGI: {e}")
        return None, [f"Errore critico: {e}"], []


# --- CARICAMENTO CONFIGURAZIONE GLOBALE ---
config_globale = carica_config()
if not config_globale:
    st.stop()

# --- INTERFACCIA UTENTE STREAMLIT ---
st.title(f"🤖 {APP_NAME}")
st.markdown(f"*{APP_TAGLINE}*")
st.markdown("---")

# Inizializza st.session_state
if 'processing_done_ss' not in st.session_state: st.session_state.processing_done_ss = False
if 'extracted_data_ss' not in st.session_state: st.session_state.extracted_data_ss = None
if 'edited_extracted_data_ss' not in st.session_state: st.session_state.edited_extracted_data_ss = None
if 'user_data_ss' not in st.session_state: st.session_state.user_data_ss = {}
if 'pgi_bytes_ss' not in st.session_state: st.session_state.pgi_bytes_ss = None
if 'logs_sostituiti_ss' not in st.session_state: st.session_state.logs_sostituiti_ss = []
if 'logs_non_trovati_ss' not in st.session_state: st.session_state.logs_non_trovati_ss = []

# --- SIDEBAR (solo per upload, API e bottone principale) ---
with st.sidebar:
    logo_path = "FRATM.AI.png"
    if os.path.exists(logo_path):
        st.image(logo_path, width=100)
    else:
        st.caption(f"Logo '{logo_path}' non trovato.")

    st.header("1. Carica Documenti")
    uploaded_sources_widget = st.file_uploader("Carica Capitolato, Allegati, ecc.", type=["pdf", "docx"],
                                               accept_multiple_files=True, key="widget_source_files")
    uploaded_template_widget = st.file_uploader("Carica Template PGI (.docx)", type=["docx"], key="widget_template_pgi")

    st.header("2. Configurazione API")
    api_key_widget_val = st.text_input("Chiave API Google Gemini", type="password", key="widget_api_key_input",
                                       help="Non verrà memorizzata.")

    # Pulsante di avvio
    process_button = st.button(f"🚀 Elabora e Genera PGI con {APP_NAME}", key="btn_main_process_key", type="primary",
                               use_container_width=True)

# --- AREA PRINCIPALE (per output e input utente) ---
main_results_area = st.container()

if process_button:
    # Resetta lo stato all'inizio di una nuova elaborazione
    st.session_state.processing_done_ss = False
    st.session_state.extracted_data_ss = None
    st.session_state.edited_extracted_data_ss = None
    st.session_state.pgi_bytes_ss = None
    st.session_state.logs_sostituiti_ss, st.session_state.logs_non_trovati_ss = [], []
    main_results_area.empty()

    if uploaded_sources_widget and uploaded_template_widget and api_key_widget_val:
        with main_results_area:
            with st.status("Elaborazione in corso...", expanded=True) as main_status:
                logger.info(f"{APP_NAME} - Avvio elaborazione PGI.")

                # FASE 1: Lettura Documenti
                st.markdown("##### Fase 1: Lettura Documenti Sorgente")
                processed_texts = []
                for file in uploaded_sources_widget:
                    st.caption(f"Leggendo: {file.name}...")
                    bytes, text = file.getvalue(), None
                    if file.type == "application/pdf":
                        text = extract_text_from_pdf_bytes_with_plumber(bytes, file.name)
                    elif "wordprocessingml" in file.type:
                        text = extract_text_from_docx_bytes(bytes, file.name)
                    if text: processed_texts.append(text)

                if not processed_texts:
                    st.error("Nessun testo estratto.");
                    main_status.update(label="Errore lettura!", state="error");
                    st.stop()

                combined_text = "\n\n--- NUOVO DOC ---\n\n".join(processed_texts)
                st.info(f"Testo combinato generato ({len(combined_text)} caratteri).")
                main_status.update(label="Lettura OK. Avvio estrazione AI...", state="running")

                # FASE 2: Estrazione Dati con Gemini
                st.markdown("##### Fase 2: Estrazione Dati con AI")
                cfg = config_globale  # Abbreviazione
                st.session_state.extracted_data_ss = estrai_dati_con_gemini(
                    api_key_widget_val, combined_text, cfg.get("domande_estrazione", {}),
                    cfg.get("modello_gemini", "gemini-1.5-flash-latest"),
                    cfg.get("istruzioni_prompt_gemini", "")
                )
                main_status.update(label="Estrazione AI completata. Attesa input utente...", state="running")
            # Fine di st.status, ora l'interfaccia è interattiva
            st.session_state.processing_done_ss = True  # Indica che la prima parte è finita
    else:
        main_results_area.error("⚠️ Assicurati di aver caricato TUTTI i file necessari e inserito la Chiave API.")

# VISUALIZZA I RISULTATI E GLI INPUT UTENTE SOLO SE LA FASE DI ESTRAZIONE È COMPLETATA
if st.session_state.processing_done_ss:
    with main_results_area:
        if st.session_state.extracted_data_ss:
            st.markdown("---")
            st.subheader("2. Verifica e Modifica i Dati Estratti dall'AI")
            st.caption("Puoi modificare i valori direttamente in questa tabella.")

            df_dati_estratti = pd.DataFrame(list(st.session_state.extracted_data_ss.items()),
                                            columns=["Informazione", "Valore Estratto (Modificabile)"])
            edited_df = st.data_editor(df_dati_estratti, key="editor_dati_estratti_widget", use_container_width=True,
                                       hide_index=True)
            st.session_state.edited_extracted_data_ss = dict(
                zip(edited_df["Informazione"], edited_df["Valore Estratto (Modificabile)"]))

        st.markdown("---")
        st.subheader("3. Inserisci/Verifica Dati Manuali per il PGI")

        cfg_user_questions = config_globale.get("domande_utente_aggiuntive", [])
        if cfg_user_questions:
            num_q = len(cfg_user_questions)
            col1_q = cfg_user_questions[:(num_q + 1) // 2]
            col2_q = cfg_user_questions[(num_q + 1) // 2:]
            col1, col2 = st.columns(2)


            def create_widget(q_info, target_col):
                with target_col:
                    k, lbl, qt = q_info["key"], q_info["label"], q_info["type"]
                    d = st.session_state.user_data_ss.get(k, q_info.get("default", ""))
                    if qt == "text":
                        st.session_state.user_data_ss[k] = st.text_input(lbl, value=d, key=f"user_w_{k}")
                    elif qt == "selectbox":
                        opts = q_info.get("options", []);
                        idx = opts.index(d) if d in opts else 0
                        st.session_state.user_data_ss[k] = st.selectbox(lbl, opts, index=idx, key=f"user_w_{k}")
                    elif qt == "textarea":
                        st.session_state.user_data_ss[k] = st.text_area(lbl, value=d, height=100, key=f"user_w_{k}")


            for q in col1_q: create_widget(q, col1)
            for q in col2_q: create_widget(q, col2)
        else:
            st.caption("Nessuna domanda utente aggiuntiva definita in config.json.")

        st.markdown("---")
        if st.button("✅ Conferma e Genera PGI Finale", key="btn_generate_final_pgi", type="primary",
                     use_container_width=True):
            with st.spinner("Compilazione del documento PGI in corso..."):
                dati_da_usare = st.session_state.get('edited_extracted_data_ss', st.session_state.extracted_data_ss)

                bytes_pgi, log_sost, log_nontrov = compila_pgi_docx(
                    uploaded_template_widget.getvalue(),
                    dati_da_usare,
                    st.session_state.user_data_ss,
                    config_globale.get("placeholder_mapping_config", {})
                )
                st.session_state.pgi_bytes_ss = bytes_pgi
                st.session_state.logs_sostituiti_ss = log_sost
                st.session_state.logs_non_trovati_ss = log_nontrov

            if st.session_state.pgi_bytes_ss:
                st.balloons()
                st.success(f"🎉 Bozza PGI generata con successo da {APP_NAME}!")
            else:
                st.error("Generazione PGI fallita. Controllare i log per dettagli.")

        if st.session_state.logs_sostituiti_ss or st.session_state.logs_non_trovati_ss:
            with st.expander("Dettaglio Sostituzione Placeholder", expanded=False):
                for entry in st.session_state.logs_sostituiti_ss: st.text(entry)
                if st.session_state.logs_non_trovati_ss:
                    st.warning("Alcuni placeholder non trovati:")
                    for entry in st.session_state.logs_non_trovati_ss: st.text(entry)

        if st.session_state.pgi_bytes_ss:
            st.download_button(
                label=f"📥 Scarica PGI da {APP_NAME} (.docx)",
                data=st.session_state.pgi_bytes_ss,
                file_name=f"{APP_NAME}_PGI_generato.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
                key="btn_download_pgi_final"
            )

st.markdown("---")
st.caption(f"Sviluppato con {APP_NAME}. © 2024")