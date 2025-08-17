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
import pandas as pd
from streamlit_agraph import agraph, Node, Edge, Config
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
import nest_asyncio

nest_asyncio.apply()

# --- NOME APPLICAZIONE E CONFIGURAZIONE PAGINA ---
APP_NAME = "FRATM.AI"
APP_TAGLINE = "Il tuo assistente AI per Piani di Gestione Informativa"

st.set_page_config(
    page_title=f"{APP_NAME} - PGI & Normativa",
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
        st.error(f"ERRORE CRITICO: Impossibile caricare '{config_file}': {e}");
        return None


# --- FUNZIONI DI ELABORAZIONE (BACKEND) ---

def extract_text_from_pdf_bytes(pdf_bytes, filename="PDF"):
    full_text = ""
    try:
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_text_content = page.extract_text(x_tolerance=1.5) or ""
                full_text += page_text_content + "\n"
                tables = page.extract_tables()
                if tables:
                    for table in tables:
                        if table and len(table) > 0:
                            markdown_table = "\n| " + " | ".join(str(h or "") for h in table[0]) + " |\n"
                            markdown_table += "| " + " | ".join(["---"] * len(table[0])) + " |\n"
                            for row in table[1:]:
                                markdown_table += "| " + " | ".join(
                                    str(c or "").replace("\n", " ") for c in row) + " |\n"
                            full_text += markdown_table
        logger.info(f"Testo estratto da '{filename}' ({len(full_text)} chars).")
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
        logger.info(f"Testo estratto da '{filename}' ({len(text)} chars).")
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
    if response.prompt_feedback.block_reason: return f"[Richiesta bloccata API - Motivo: {response.prompt_feedback.block_reason}]"
    return risposta_llm.strip() if risposta_llm else ""


def estrai_dati_con_gemini(api_key, testo, domande_cfg, modello_cfg, istruzioni_cfg, status_ui=None):
    global gemini_api_cache
    extracted_data = {}
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name=modello_cfg)
    except Exception as e:
        st.error(f"Errore inizializzazione Modello Gemini: {e}");
        return None

    hash_testo = hashlib.sha256(testo.encode('utf-8')).hexdigest()[:16]
    for i, (key, domanda) in enumerate(domande_cfg.items()):
        progress_text = f"Estrazione per '{key}' ({i + 1}/{len(domande_cfg)})..."
        if status_ui: status_ui.update(label=f"Fase 2: {progress_text}")

        cache_key = f"{modello_cfg}_{key}_{hash_testo}"
        if cache_key in gemini_api_cache:
            risposta = gemini_api_cache[cache_key];
            st.caption(f"Risposta per '{key}' caricata da cache.")
        else:
            st.caption(f"Chiamata API per '{key}'...")
            prompt = f"{istruzioni_cfg}\n\nDOMANDA SPECIFICA:\n{domanda}\n\nTESTO DA ANALIZZARE:\n---\n{testo[:700000]}\n---\n\nRISPOSTA:"
            try:
                risposta = _call_gemini_api_with_retry(model, prompt, key)
                gemini_api_cache[cache_key] = risposta;
                save_cache(gemini_api_cache)
            except RetryError as re_e:
                st.error(f"Chiamata API fallita per '{key}': {re_e.last_attempt.exception()}");
                risposta = f"[Errore API persistente]"
            except Exception as e:
                st.error(f"Errore API per '{key}': {e}");
                risposta = f"[Errore API imprevisto]"
                if "api key not valid" in str(e).lower(): st.stop()
        extracted_data[key] = risposta
        time.sleep(1.2)
    return extracted_data


def compila_pgi_docx(template_bytes, extracted_data, user_data, config_map):
    sost_log, nontrov_log = [], []
    try:
        doc = DocxDocument(BytesIO(template_bytes))
        final_map = {}
        for pk, dk in config_map.get("map_extracted_to_pgi", {}).items(): final_map[pk] = extracted_data.get(dk,
                                                                                                             f"[{dk}-N/D]")
        for pk, uk in config_map.get("map_user_to_pgi", {}).items(): final_map[pk] = user_data.get(uk, f"[{uk}-N/D]")
        final_map.update(config_map.get("manual_placeholders", {}))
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
        f_stream = BytesIO()
        doc.save(f_stream);
        f_stream.seek(0)
        return f_stream.getvalue(), sost_log, nontrov_log
    except Exception as e:
        logger.error(f"Errore critico compilazione PGI: {e}", exc_info=True);
        st.error(f"ERRORE generazione PGI: {e}");
        return None, [f"Errore critico: {e}"], []


@st.cache_resource(show_spinner="Caricamento base di conoscenza normativa (RAG)...")
def get_rag_retriever(api_key):
    index_path = "faiss_uni11337_index"
    if not api_key: st.error("Chiave API necessaria per RAG."); return None
    if not os.path.isdir(index_path): st.error(f"Indice RAG non trovato."); return None
    try:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
        vector_store = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
        return vector_store.as_retriever(search_kwargs={"k": 4})
    except Exception as e:
        st.error(f"Errore caricamento indice RAG: {e}"); return None


def query_rag_normativa(api_key, user_question, retriever):
    if not retriever: return "Errore: Retriever RAG non inizializzato."
    synonym_map = {"bim manager": ["gestore bim"], "bim coordinator": ["coordinatore bim"], "acdat": ["cde"],
                   "lod": ["livello di fabbogno informativo"]}
    expanded_question = user_question
    found_synonyms = [syn for key, syn_list in synonym_map.items() if key in user_question.lower() for syn in syn_list
                      if syn not in user_question.lower()]
    if found_synonyms: expanded_question += f" (considera anche: {', '.join(found_synonyms)})"
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.1, google_api_key=api_key)
        prompt_template_str = """Sei un esperto della normativa UNI 11337. Usa ESCLUSIVAMENTE il contesto fornito per rispondere. Se non trovi la risposta, dillo. Rispondi in italiano. Contesto: {context} Domanda: {question} Risposta Precisa:"""
        QA_CHAIN_PROMPT = PromptTemplate.from_template(prompt_template_str)
        qa_chain = RetrievalQA.from_chain_type(llm, retriever=retriever, chain_type_kwargs={"prompt": QA_CHAIN_PROMPT},
                                               return_source_documents=True)
        result = qa_chain.invoke({"query": expanded_question})
        final_answer = result.get("result", "Nessuna risposta generata.")
        sources = {(doc.metadata.get('source', 'N/D'), doc.metadata.get('page', 'N/D')) for doc in
                   result.get("source_documents", [])}
        if sources:
            final_answer += "\n\n---\n*Fonti dalla Normativa:*\n" + "\n".join(
                [f"- **{src}** (pag. ~{pag})" for src, pag in sorted(list(sources))])
        return final_answer
    except Exception as e:
        st.error(f"Errore query RAG: {e}"); return "Si è verificato un errore."


# Insieme alle altre funzioni di backend
def simula_impatto(lod, freq, use_4d5d, classificazione, automazione_verifiche, esperienza_team):
    """
    Simula l'impatto di diverse scelte di gestione PGI.
    Restituisce un dizionario con i valori di impatto.
    NOTA: La logica qui è FITTIZIA e serve solo per la demo.
    """

    # Mappature dei moltiplicatori di impatto
    costo_lod_mult = {'LOD 200': 0.8, 'LOD 300': 1.0, 'LOD 350': 1.4, 'LOD 400': 1.9}
    costo_4d5d_mult = 1.25 if use_4d5d else 1.0
    costo_team_mult = {'Junior': 0.85, 'Standard': 1.0, 'Senior': 1.2}
    costo_class_mult = {'Nessuna': 0.95, 'Standard (es. UniClass)': 1.0, 'Custom Avanzata': 1.1}

    rischio_freq_mult = {'Mensile': 1.6, 'Bisettimanale': 1.0, 'Settimanale': 0.7}
    rischio_automazione_mult = {'Solo Manuale': 1.4, 'Clash Detection Automatica': 1.0, 'Code Checking Avanzato': 0.6}
    rischio_team_mult = {'Junior': 1.2, 'Standard': 1.0, 'Senior': 0.85}

    qualita_class_mult = {'Nessuna': 0.7, 'Standard (es. UniClass)': 1.0, 'Custom Avanzata': 1.3}
    qualita_lod_mult = {'LOD 200': 0.8, 'LOD 300': 1.0, 'LOD 350': 1.2, 'LOD 400': 1.5}

    # Calcoli
    costo_modellazione = costo_lod_mult.get(lod, 1.0) * costo_4d5d_mult * costo_team_mult.get(esperienza_team,
                                                                                              1.0) * costo_class_mult.get(
        classificazione, 1.0)
    rischio_interferenze = rischio_freq_mult.get(freq, 1.0) * rischio_automazione_mult.get(automazione_verifiche,
                                                                                           1.0) * rischio_team_mult.get(
        esperienza_team, 1.0)
    qualita_dati_asset = qualita_class_mult.get(classificazione, 1.0) * qualita_lod_mult.get(lod, 1.0)

    # La complessità è una combinazione degli altri fattori
    complessita_gestionale = (costo_modellazione + (2.0 - rischio_interferenze) + qualita_dati_asset) / 3.0

    return {
        "costo_modellazione": costo_modellazione,
        "rischio_interferenze": rischio_interferenze,
        "qualita_dati_asset": qualita_dati_asset,
        "complessita_gestionale": complessita_gestionale
    }


# --- CARICAMENTO CONFIGURAZIONE ---
config_globale = carica_config("config.json")
config_demo_live = carica_config("config_live_demo.json")
if not config_globale or not config_demo_live:
    st.error("Errore critico: uno o più file di configurazione mancanti.")
    st.stop()

# --- INTERFACCIA UTENTE STREAMLIT ---
st.title(f"🤖 {APP_NAME}");
st.markdown(f"*{APP_TAGLINE}*")

# --- INIZIALIZZAZIONE COMPLETA DELLO STATO DELLA SESSIONE (SESSION STATE) ---
keys_to_initialize = {
    'api_key': "", 'user_data': {}, 'rag_history': [],
    'an_processing_done': False, 'an_extracted_data': None,
    'an_edited_data': None, 'an_pgi_bytes': None, 'an_graph_data': None,
    'an_logs_sost': [], 'an_logs_nontrov': []
}
for key, default_value in keys_to_initialize.items():
    if key not in st.session_state:
        st.session_state[key] = default_value

# --- SIDEBAR (INPUT COMUNI) ---
with st.sidebar:
    logo_path = "FRATM.AI.png"
    if os.path.exists(logo_path): st.image(logo_path, width=100)
    st.header("Configurazione Globale")
    st.session_state.api_key = st.text_input("Chiave API Google Gemini", type="password", key="widget_api_key_global",
                                             value=st.session_state.api_key)
    uploaded_template_sidebar = st.file_uploader("Carica Template PGI (.docx)", type="docx",
                                                 key="widget_template_pgi_sidebar")

# --- STRUTTURA A TAB ---
tab_guidato, tab_analizzatore, tab_simulatore, tab_chat = st.tabs([
    "**✨ Generatore Guidato**", "**📄 Analizzatore CI**",
    "**⚖️ Simulatore di Scenari**", "**💬 Chat con la Normativa**"
])

with tab_guidato:
    st.header("Crea un PGI da Zero (Senza Capitolato Informativo)")
    with st.form("guided_pgi_form"):
        st.subheader("Fase 1: Dati Generali")
        dati_guidati_form = {}  # Dizionario temporaneo per il form
        dati_guidati_form['nome_progetto'] = st.text_input("Nome Progetto")
        dati_guidati_form['stazione_appaltante'] = st.text_input("Committente")
        st.subheader("Fase 2: Obiettivi BIM")
        usi_bim_opzioni = config_globale.get("elenco_usi_bim", ["Coordinamento 3D", "Stima Costi (5D)"])
        dati_guidati_form['usi_bim_richiesti'] = st.multiselect("Seleziona gli Usi del Modello:", usi_bim_opzioni)
        st.subheader("Fase 3: Team")
        dati_guidati_form['bim_manager_nome'] = st.text_input("Nome BIM Manager")
        submitted = st.form_submit_button("🚀 Genera PGI Guidato", use_container_width=True)
        if submitted:
            if uploaded_template_sidebar:
                with st.spinner("Generazione PGI Guidato..."):
                    dati_guidati_form['usi_bim_richiesti'] = "\n".join(
                        [f"* {item}" for item in dati_guidati_form['usi_bim_richiesti']])
                    cfg_map = config_globale.get("placeholder_mapping_config", {})
                    # Per la compilazione, passiamo un dizionario 'user' per coerenza con l'analizzatore
                    bytes_pgi, _, _ = compila_pgi_docx(uploaded_template_sidebar.getvalue(), {}, dati_guidati_form,
                                                       cfg_map)
                    if bytes_pgi:
                        st.success("PGI Guidato generato!")
                        st.download_button("📥 Scarica PGI Guidato", data=bytes_pgi,
                                           file_name=f"{APP_NAME}_PGI_Guidato.docx", use_container_width=True,
                                           key="download_guidato")
            else:
                st.error("Carica un Template PGI nella sidebar.")

with tab_analizzatore:
    st.header("Analizza un Capitolato Informativo Esistente")
    col_input_an, col_output_an = st.columns([2, 3])
    with col_input_an:
        st.subheader("1. Carica i Documenti da Analizzare")
        uploaded_sources_an = st.file_uploader("Carica CI e Allegati", accept_multiple_files=True,
                                               key="uploader_sources_an")
        st.subheader("2. Scegli una Modalità di Esecuzione")
        run_demo_live_an = st.button("🚀 Demo Live Rapida", use_container_width=True, key="btn_demo_live_an")
        run_full_process_an = st.button("⚙️ Elaborazione Completa", use_container_width=True, key="btn_full_an")
        run_demo_preloaded_an = st.button("🚄 Demo Precaricata", use_container_width=True, key="btn_preloaded_an")

    trigger_an = "live_demo" if run_demo_live_an else "full_process" if run_full_process_an else "preloaded_demo" if run_demo_preloaded_an else None

    if trigger_an:
        st.session_state.an_processing_done = False;
        st.session_state.an_extracted_data = None;
        st.session_state.an_pgi_bytes = None;
        st.session_state.an_graph_data = None
        col_output_an.empty()

        with col_output_an:
            if trigger_an == "preloaded_demo":
                with st.status("Caricamento dati demo...", expanded=True) as status:
                    try:
                        with open("demo_files/demo_extracted_data.json", 'r', encoding='utf-8') as f:
                            st.session_state.an_extracted_data = json.load(f)
                        with open("demo_files/demo_graph_data.json", 'r', encoding='utf-8') as f:
                            st.session_state.an_graph_data = json.load(f)
                        with open("demo_files/demo_user_inputs.json", 'r', encoding='utf-8') as f:
                            st.session_state.user_data = json.load(f)
                        st.success("Dati demo caricati!");
                        status.update(label="Dati pronti.", state="complete");
                        st.session_state.an_processing_done = True
                    except Exception as e:
                        st.error(f"Errore caricamento file demo: {e}"); st.stop()
            elif (trigger_an in ["live_demo",
                                 "full_process"]) and uploaded_sources_an and uploaded_template_sidebar and st.session_state.api_key:
                with st.status("Elaborazione in corso...", expanded=True) as status:
                    domande_da_usare = config_demo_live.get("domande_estrazione",
                                                            {}) if trigger_an == "live_demo" else config_globale.get(
                        "domande_estrazione", {})
                    status.update(label="Fase 1: Lettura documenti...")
                    processed_texts = [extract_text_from_pdf_bytes(f.getvalue(),
                                                                   f.name) if f.type == "application/pdf" else extract_text_from_docx_bytes(
                        f.getvalue(), f.name) for f in uploaded_sources_an]
                    combined_text = "\n\n--- NUOVO DOC ---\n\n".join(filter(None, processed_texts))
                    if not combined_text: st.error("Nessun testo estratto."); status.update(label="Errore lettura!",
                                                                                            state="error"); st.stop()

                    status.update(label="Lettura OK. Avvio estrazione AI...")
                    cfg = config_globale
                    st.session_state.an_extracted_data = estrai_dati_con_gemini(st.session_state.api_key, combined_text,
                                                                                domande_da_usare,
                                                                                cfg.get("modello_gemini"),
                                                                                cfg.get("istruzioni_prompt_gemini"),
                                                                                status_ui=status)
                    status.update(label="Estrazione AI completata!", state="complete")
                    if st.session_state.an_extracted_data: st.session_state.an_processing_done = True
            else:
                col_output_an.error(
                    "⚠️ Assicurati di aver caricato i file sorgente, il template PGI e inserito la Chiave API.")

    if st.session_state.an_processing_done:
        with col_output_an:
            st.subheader("2. Grafo delle Dipendenze (Demo)")
            if st.session_state.an_graph_data:
                nodes = [Node(id=n['id'], label=n['label'], shape=n.get('shape'), color=n.get('color')) for n in
                         st.session_state.an_graph_data.get('nodes', [])]
                edges = [Edge(source=e['source'], target=e['target'], label=e.get('label')) for e in
                         st.session_state.an_graph_data.get('edges', [])]
                config = Config(width='100%', height=600, directed=True, physics=False,
                                hierarchical={"enabled": True, "direction": "UD"})
                agraph(nodes=nodes, edges=edges, config=config)

            st.subheader("3. Verifica e Modifica Dati Estratti")
            if st.session_state.an_extracted_data:
                df = pd.DataFrame(list(st.session_state.an_extracted_data.items()),
                                  columns=["Informazione", "Valore (Modificabile)"])
                edited_df = st.data_editor(df, key="editor_data_an", use_container_width=True, hide_index=True)
                st.session_state.an_edited_data = dict(
                    zip(edited_df["Informazione"], edited_df["Valore (Modificabile)"]))

            st.subheader("4. Input Manuale e Generazione Finale")
            cfg_user_q = config_globale.get("domande_utente_aggiuntive", [])
            if cfg_user_q:
                c1, c2 = st.columns(2)
                for i, q_info in enumerate(cfg_user_q):
                    target_col = c1 if i % 2 == 0 else c2
                    with target_col:
                        key, label, q_type = q_info["key"], q_info["label"], q_info["type"]
                        default = st.session_state.user_data.get(key, q_info.get("default", ""))
                        if q_type == "text":
                            st.session_state.user_data[key] = st.text_input(label, value=default,
                                                                            key=f"user_w_an_{key}")
                        elif q_type == "selectbox":
                            opts = q_info.get("options", []);
                            idx = opts.index(default) if default in opts else 0
                            st.session_state.user_data[key] = st.selectbox(label, opts, index=idx,
                                                                           key=f"user_w_an_{key}")
                        elif q_type == "textarea":
                            st.session_state.user_data[key] = st.text_area(label, value=default, height=100,
                                                                           key=f"user_w_an_{key}")

            st.markdown("---")
            if st.button("✅ Conferma e Genera PGI Finale", key="btn_generate_pgi_an", type="primary",
                         use_container_width=True):
                with st.spinner("Compilazione PGI..."):
                    dati_per_pgi = st.session_state.an_edited_data if st.session_state.an_edited_data is not None else st.session_state.an_extracted_data
                    if uploaded_template_sidebar and dati_per_pgi:
                        st.session_state.an_pgi_bytes, st.session_state.an_logs_sost, st.session_state.an_logs_nontrov = compila_pgi_docx(
                            uploaded_template_sidebar.getvalue(), dati_per_pgi, st.session_state.user_data,
                            config_globale.get("placeholder_mapping_config", {}))
                        if st.session_state.an_pgi_bytes: st.success("Documento PGI compilato!")
                    else:
                        st.error("Dati o template PGI non disponibili.")

            if st.session_state.an_pgi_bytes:
                with st.expander("Dettaglio Sostituzione Placeholder", expanded=False):
                    for entry in st.session_state.an_logs_sost: st.text(entry)
                    if st.session_state.an_logs_nontrov:
                        st.warning("Alcuni placeholder non trovati:");
                        for entry in st.session_state.an_logs_nontrov: st.text(entry)
                st.download_button(label=f"📥 Scarica PGI da {APP_NAME}", data=st.session_state.an_pgi_bytes,
                                   file_name=f"{APP_NAME}_PGI.docx",
                                   mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                   use_container_width=True)

# --- TAB 3: SIMULATORE DI SCENARI (VERSIONE MIGLIORATA E COMPLETA) ---
with tab_simulatore:
    st.header("⚖️ Simulatore di Scenari PGI")
    st.caption(
        "Usa le leve per configurare uno scenario di gestione informativa e valutarne l'impatto stimato su costi, rischi e qualità dei dati.")
    st.markdown("---")

    col_sim1, col_sim2 = st.columns([2, 3])  # Colonna input più stretta

    with col_sim1:
        st.subheader("Configura lo Scenario Strategico")

        st.markdown("**Geometria e Informazioni**")
        lod_scenario = st.select_slider(
            "Livello di Dettaglio (LOD) Medio Richiesto:",
            options=['LOD 200', 'LOD 300', 'LOD 350', 'LOD 400'],
            value='LOD 300'
        )
        classificazione_scenario = st.selectbox(
            "Sistema di Classificazione Dati:",
            options=['Nessuna', 'Standard (es. UniClass)', 'Custom Avanzata'],
            index=1,
            help="Un sistema di classificazione robusto aumenta i costi iniziali ma migliora drasticamente l'usabilità dei dati per il Facility Management."
        )
        include_4d5d_scenario = st.checkbox(
            "Includi Gestione Tempi e Costi (4D/5D)",
            value=True,
            help="Richiede una strutturazione più rigorosa dei dati e aumenta la complessità gestionale."
        )

        st.markdown("**Processi e Coordinamento**")
        freq_scenario = st.select_slider(
            "Frequenza Coordinamento:",
            options=['Mensile', 'Bisettimanale', 'Settimanale'],
            value='Bisettimanale'
        )
        automazione_verifiche_scenario = st.selectbox(
            "Livello Automazione Verifiche:",
            options=['Solo Manuale', 'Clash Detection Automatica', 'Code Checking Avanzato'],
            index=1,
            help="Il Code Checking avanzato (es. Solibri) riduce drasticamente gli errori non geometrici ma richiede più effort di setup."
        )

        st.markdown("**Risorse e Team**")
        esperienza_team_scenario = st.selectbox(
            "Esperienza del Team di Progettazione:",
            options=['Junior', 'Standard', 'Senior'],
            index=1,
            help="Un team senior ha costi orari più alti ma può essere più efficiente e richiedere meno supervisione."
        )

    with col_sim2:
        st.subheader("Dashboard di Impatto Stimato")

        # Chiama la funzione di simulazione con tutti i nuovi parametri
        impatto = simula_impatto(
            lod_scenario,
            freq_scenario,
            include_4d5d_scenario,
            classificazione_scenario,
            automazione_verifiche_scenario,
            esperienza_team_scenario
        )

        st.markdown("**Indicatori Economici e di Rischio**")
        c1, c2 = st.columns(2)
        c1.metric(
            "Indice Costi di Modellazione",
            f"{impatto['costo_modellazione']:.1f}x",
            delta=f"{(impatto['costo_modellazione'] - 1.0):.0%}",
            delta_color="inverse",
            help="Stima dell'impatto sui costi di produzione dei modelli rispetto a uno scenario standard (1.0x)."
        )
        c2.metric(
            "Indice Rischio Interferenze in Cantiere",
            f"{impatto['rischio_interferenze']:.1f}x",
            delta=f"{(impatto['rischio_interferenze'] - 1.0):.0%}",
            delta_color="inverse",
            help="Stima del rischio residuo di clash e problemi di coordinamento in fase esecutiva (più basso è, meglio è)."
        )

        st.markdown("**Indicatori di Qualità e Complessità**")
        c3, c4 = st.columns(2)
        c3.metric(
            "Qualità Dati per Facility Management",
            f"{impatto['qualita_dati_asset']:.1f}x",
            delta=f"{(impatto['qualita_dati_asset'] - 1.0):.0%}",
            help="Stima della completezza e usabilità dei dati per le future fasi di gestione e manutenzione."
        )
        c4.metric(
            "Indice Complessità Gestionale",
            f"{impatto['complessita_gestionale']:.1f}x",
            delta=f"{(impatto['complessita_gestionale'] - 1.0):.0%}",
            delta_color="inverse",
            help="Stima dello sforzo necessario per gestire i flussi informativi definiti."
        )

    st.markdown("---")
    if st.button("Genera Bozza di PGI basata su questo Scenario", use_container_width=True, key="btn_sim_gen"):
        st.info(
            "Funzionalità in sviluppo: In futuro, questa opzione genererà un PGI completo che riflette le decisioni strategiche prese in questo simulatore.")

with tab_chat:
    st.header("Interroga la Normativa UNI 11337")
    if not st.session_state.api_key:
        st.warning("Inserisci la tua chiave API nella Sidebar per attivare la chat.")
    else:
        rag_retriever = get_rag_retriever(st.session_state.api_key)
        if rag_retriever:
            for message in st.session_state.rag_history:
                with st.chat_message(message["role"]): st.markdown(message["content"])
            if user_question := st.chat_input("Es: Che cos'è un oGI?"):
                st.session_state.rag_history.append({"role": "user", "content": user_question})
                with st.chat_message("user"): st.markdown(user_question)
                with st.chat_message("assistant"):
                    with st.spinner("Ricerca..."):
                        response = query_rag_normativa(st.session_state.api_key, user_question, rag_retriever)
                        st.markdown(response)
                        st.session_state.rag_history.append({"role": "assistant", "content": response})

st.markdown("---");
st.caption(f"Sviluppato con {APP_NAME}. © 2024")