import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Document Question-Answering Assistant")
st.write("Ask questions and find relevant answers directly from your PDF.")


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def extract_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append((page_number, page_text))

    return pages


def create_chunks(pages):
    chunks = []

    for page_number, page_text in pages:
        paragraphs = re.split(r'\n+', page_text)

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if len(paragraph) > 30:
                chunks.append({
                    "text": paragraph,
                    "page": page_number
                })

    return chunks


uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:
    pages = extract_pdf(uploaded_file)
    chunks = create_chunks(pages)

    if not chunks:
        st.error("No readable text found in this PDF.")
        st.stop()

    st.success("PDF uploaded successfully!")

    with st.expander("View extracted PDF content"):
        st.text_area(
            "Extracted text",
            "\n\n".join(page[1] for page in pages),
            height=250
        )

    with st.spinner("Understanding your document..."):
        model = load_model()
        chunk_texts = [chunk["text"] for chunk in chunks]
        embeddings = model.encode(chunk_texts)

    st.divider()
    st.subheader("💬 Ask Your Document")

    question = st.text_input("Enter your question")

    if question:
        question_embedding = model.encode([question])

        scores = cosine_similarity(
            question_embedding,
            embeddings
        )[0]

        top_indices = scores.argsort()[-5:][::-1]

        st.subheader("🤖 Relevant Information")

        if scores[top_indices[0]] < 0.30:
            st.warning(
                "I couldn't find sufficiently relevant information "
                "in this document. Try rephrasing your question."
            )
        else:
            for index in top_indices:
                if scores[index] >= 0.30:
                    st.markdown(
                        f"**Page {chunks[index]['page']}**"
                    )
                    st.write(chunks[index]["text"])
                    st.divider()

        st.caption(
            "The information above is retrieved directly from your PDF. "
            "Read it in context before using it as a final answer."
        )

else:
    st.info("Upload a PDF to get started.")