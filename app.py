
import streamlit as st
import re
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# PAGE SETTINGS
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Document Question-Answering Assistant")
st.write("Upload a PDF and ask questions based on its content.")

# LOAD AI MODEL
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# EXTRACT PDF TEXT
def extract_pdf(file):
    reader = PdfReader(file)
    pages = []

    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": number,
                "text": text
            })

    return pages


# CLEAN TEXT
def clean_text(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


# SPLIT TEXT INTO SMALLER CHUNKS
def create_chunks(pages, chunk_size=900, overlap=150):
    chunks = []

    for page in pages:
        text = clean_text(page["text"])

        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            if end < len(text):
                split_point = text.rfind(" ", start, end)

                if split_point > start:
                    end = split_point

            content = text[start:end].strip()

            if content:
                chunks.append({
                    "text": content,
                    "page": page["page"]
                })

            if end >= len(text):
                break

            start = max(end - overlap, start + 1)

    return chunks


# SEARCH RELEVANT CONTENT
def retrieve_context(question, chunks):

    model = load_model()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    scores = cosine_similarity(
        question_embedding,
        embeddings
    )[0]

    ranked = []

    for index, chunk in enumerate(chunks):
        ranked.append({
            "text": chunk["text"],
            "page": chunk["page"],
            "score": float(scores[index])
        })

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    if not ranked or ranked[0]["score"] < 0.25:
        return []

    # Select relevant passages
    selected = [
        item for item in ranked
        if item["score"] >= max(0.25, ranked[0]["score"] * 0.75)
    ][:5]

    return selected


# DISPLAY ANSWER
def generate_answer(results):

    if not results:
        return None

    answer = "\n\n".join(
        result["text"] for result in results
    )

    pages = sorted(set(
        result["page"] for result in results
    ))

    return {
        "text": answer,
        "pages": pages
    }


# MAIN APPLICATION
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:

    pages = extract_pdf(uploaded_file)

    if not pages:
        st.error("No readable text found in this PDF.")
        st.stop()

    chunks = create_chunks(pages)

    st.success(
        f"PDF uploaded successfully! "
        f"{len(pages)} pages extracted."
    )

    with st.expander("📄 View Extracted PDF Information"):

        for page in pages:
            st.markdown(f"**Page {page['page']}**")
            st.write(page["text"])

    st.divider()

    st.subheader("💬 Ask Your Document")

    question = st.text_input(
        "Enter your question:",
        placeholder="Explain the characteristics of software"
    )

    if st.button("Find Answer", type="primary"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            with st.spinner("Searching your document..."):

                results = retrieve_context(question, chunks)
                answer = generate_answer(results)

            st.subheader("🤖 Retrieved Answer")

            if answer:

                st.write(answer["text"])

                st.subheader("📚 Retrieved Sources")

                for page_number in answer["pages"]:
                    st.write(f"📄 Page {page_number}")

            else:
                st.warning(
                    "The answer was not found in the uploaded document."
                )

else:
    st.info("Please upload a PDF to get started.")
