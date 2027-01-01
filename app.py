
import streamlit as st
import re
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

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

        content = page.extract_text() or ""

        if content.strip():
            pages.append({
                "page": number,
                "text": content
            })

    return pages


# CLEAN TEXT
def clean_text(text):

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)

    return text.strip()


# CREATE CHUNKS
def create_chunks(pages, chunk_size=1000, overlap=150):

    chunks = []

    for page in pages:

        text = clean_text(page["text"])

        paragraphs = re.split(r"\n+", text)

        current_chunk = ""

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            if len(current_chunk) + len(paragraph) <= chunk_size:

                current_chunk += paragraph + "\n"

            else:

                if current_chunk.strip():

                    chunks.append({
                        "text": current_chunk.strip(),
                        "page": page["page"]
                    })

                previous = current_chunk[-overlap:] if current_chunk else ""

                current_chunk = previous + "\n" + paragraph + "\n"

                # Split unusually long paragraphs
                while len(current_chunk) > chunk_size:

                    part = current_chunk[:chunk_size]

                    chunks.append({
                        "text": part.strip(),
                        "page": page["page"]
                    })

                    current_chunk = current_chunk[
                        chunk_size - overlap:
                    ]

        if current_chunk.strip():

            chunks.append({
                "text": current_chunk.strip(),
                "page": page["page"]
            })

    return chunks


# CACHE DOCUMENT EMBEDDINGS
@st.cache_data(show_spinner=False)
def create_embeddings(texts):

    model = load_model()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    return embeddings.tolist()


# REMOVE COMMON WORDS FOR KEYWORD MATCHING
STOP_WORDS = {
    "the", "is", "are", "was", "were", "what", "why",
    "how", "when", "where", "who", "which", "explain",
    "describe", "define", "discuss", "give", "write",
    "about", "with", "from", "that", "this", "these",
    "those", "and", "or", "of", "in", "on", "to",
    "for", "a", "an", "it", "its", "can", "could",
    "would", "should", "do", "does", "did", "by",
    "be", "as", "at", "into", "their", "there"
}


def get_keywords(text):

    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    return set(
        word for word in words
        if word not in STOP_WORDS and len(word) > 1
    )


# HYBRID SEARCH
def semantic_search(question, chunks):

    if not chunks:
        return None

    model = load_model()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = create_embeddings(texts)

    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    semantic_scores = cosine_similarity(
        question_embedding,
        embeddings
    )[0]

    question_keywords = get_keywords(question)

    ranked = []

    for index, chunk in enumerate(chunks):

        chunk_keywords = get_keywords(chunk["text"])

        if question_keywords:

            matched = question_keywords.intersection(
                chunk_keywords
            )

            keyword_score = (
                len(matched) / len(question_keywords)
            )

        else:
            keyword_score = 0

        semantic_score = float(semantic_scores[index])

        # Combine semantic and keyword relevance
        final_score = (
            0.65 * semantic_score
            + 0.35 * keyword_score
        )

        ranked.append({
            "text": chunk["text"],
            "page": chunk["page"],
            "score": final_score,
            "semantic_score": semantic_score
        })

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    if not ranked:
        return None

    best_score = ranked[0]["score"]

    # Reject unrelated results
    if best_score < 0.25:
        return None

    selected = []
    seen_texts = set()

    for item in ranked:

        if len(selected) >= 4:
            break

        if item["score"] < max(0.25, best_score * 0.75):
            continue

        normalized = re.sub(
            r"\s+",
            " ",
            item["text"].lower()
        ).strip()

        if normalized in seen_texts:
            continue

        # Avoid highly overlapping duplicate passages
        duplicate = False

        for previous in selected:

            old_words = set(
                previous["text"].lower().split()
            )

            new_words = set(
                item["text"].lower().split()
            )

            if old_words and new_words:

                overlap = len(old_words & new_words) / len(
                    old_words | new_words
                )

                if overlap > 0.65:
                    duplicate = True
                    break

        if duplicate:
            continue

        seen_texts.add(normalized)
        selected.append(item)

    if not selected:
        return None

    return {
        "text": "\n\n".join(
            item["text"] for item in selected
        ),
        "pages": sorted(
            set(item["page"] for item in selected)
        )
    }


# RETRIEVE ANSWER
def retrieve_answer(question, chunks):

    return semantic_search(question, chunks)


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
        f"PDF uploaded successfully! {len(pages)} pages extracted."
    )

    with st.expander("📄 View Extracted PDF Information"):

        for page in pages:

            st.markdown(f"**Page {page['page']}**")
            st.write(page["text"])

    st.divider()

    st.subheader("💬 Ask Your Document")

    with st.form(key="question_form"):

        question = st.text_input(
            "Enter your question:"
        )

        submitted = st.form_submit_button(
            "Find Answer",
            type="primary"
        )

    if submitted:

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Searching your document..."):

                answer = retrieve_answer(
                    question,
                    chunks
                )

            st.subheader("🤖 Retrieved Answer")

            if answer:

                st.write(answer["text"])

                st.subheader("📚 Retrieved Sources")

                for page_number in answer["pages"]:

                    st.write(f"📄 Page {page_number}")

            else:

                st.warning(
                    "Relevant information was not found "
                    "in the uploaded document. Try rephrasing "
                    "your question."
                )

else:

    st.info("Please upload a PDF to get started.")
