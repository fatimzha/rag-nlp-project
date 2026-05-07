# app.py

import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import google.generativeai as genai

st.set_page_config(
    page_title="Projet RAG NLP",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Chatbot RAG avec PDF")
st.write("Importer un PDF et poser des questions.")

# API Gemini
api_key = st.text_input("Entrer votre clé API Gemini", type="password")

# Upload PDF
uploaded_file = st.file_uploader(
    "Importer un fichier PDF",
    type=["pdf"]
)

# Fonction extraction texte
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""

    for page in reader.pages:
        content = page.extract_text()

        if content:
            text += content + "\n"

    return text

# Fonction découpage
def split_text(text, chunk_size=500):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    return chunks

# Charger modèle embeddings
@st.cache_resource
def load_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

# Créer index FAISS
def create_faiss_index(chunks, model):

    embeddings = model.encode(chunks)

    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(
        embeddings.shape[1]
    )

    index.add(embeddings)

    return index, embeddings

# Recherche passages pertinents
def search_chunks(question, chunks, model, index, k=3):

    question_embedding = model.encode([question])

    question_embedding = np.array(
        question_embedding
    ).astype("float32")

    distances, indices = index.search(
        question_embedding,
        k
    )

    results = [chunks[i] for i in indices[0]]

    return results

# Génération réponse Gemini
def generate_answer(question, context, api_key):

    genai.configure(api_key=api_key)

    model = genai.GenerativeModel(
        "gemini-2.5-flash"
    )

    prompt = f"""
Tu es un assistant NLP intelligent.

Réponds uniquement à partir du contexte.

Si l'information n'existe pas :
"Je ne trouve pas cette information dans le document."

Contexte :
{context}

Question :
{question}

Réponse :
"""

    response = model.generate_content(prompt)

    return response.text

# Traitement principal
if uploaded_file is not None:

    if api_key:

        with st.spinner("Lecture du PDF..."):

            text = extract_text_from_pdf(
                uploaded_file
            )

        st.success("PDF chargé avec succès")

        with st.expander("Voir texte extrait"):
            st.write(text[:3000])

        chunks = split_text(text)

        st.info(
            f"Nombre de chunks : {len(chunks)}"
        )

        model = load_model()

        index, embeddings = create_faiss_index(
            chunks,
            model
        )

        question = st.text_input(
            "Poser une question"
        )

        if question:

            with st.spinner(
                "Recherche et génération..."
            ):

                relevant_chunks = search_chunks(
                    question,
                    chunks,
                    model,
                    index
                )

                context = "\n\n".join(
                    relevant_chunks
                )

                answer = generate_answer(
                    question,
                    context,
                    api_key
                )

            st.subheader("✅ Réponse")

            st.write(answer)

            with st.expander(
                "Passages utilisés"
            ):

                for i, chunk in enumerate(
                    relevant_chunks
                ):

                    st.markdown(
                        f"### Passage {i+1}"
                    )

                    st.write(chunk)

    else:
        st.warning(
            "Ajouter votre clé API Gemini"
        )
