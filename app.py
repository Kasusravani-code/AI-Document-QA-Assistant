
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


# LOAD MODEL
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# EXTRACT PDF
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


# MAIN TOPIC HEADINGS
HEADINGS = [
    "Characteristics of software",
    "Evolution of Software Engineering",
    "Necessity of Software Evolution",
    "Software development projects",
    "Exploratory style of software developments",
    "Emergence of software engineering",
    "Notable changes in software development practices",
    "Computer system engineering",
    "Software Life Cycle Models",
    "Waterfall model",
    "Rapid application development",
    "Applicability of RAD Model",
    "Agile development model",
    "Extreme Programming",
    "Scrum",
    "Spiral model",
    "Changing Nature of Software"
]


# TOPIC ALIASES
ALIASES = {
    "Characteristics of software": [
        "characteristics of software",
        "software characteristics"
    ],
    "Evolution of Software Engineering": [
        "evolution of software engineering",
        "evolution of software"
    ],
    "Necessity of Software Evolution": [
        "necessity of software evolution",
        "why software evolution is necessary"
    ],
    "Software development projects": [
        "software development projects",
        "software development project"
    ],
    "Exploratory style of software developments": [
        "exploratory style",
        "exploratory style of software development"
    ],
    "Emergence of software engineering": [
        "emergence of software engineering"
    ],
    "Notable changes in software development practices": [
        "notable changes",
        "changes in software development practices"
    ],
    "Computer system engineering": [
        "computer system engineering"
    ],
    "Software Life Cycle Models": [
        "software life cycle models",
        "life cycle models"
    ],
    "Waterfall model": [
        "waterfall model",
        "waterfall"
    ],
    "Rapid application development": [
        "rapid application development",
        "rad model"
    ],
    "Applicability of RAD Model": [
        "applicability of rad model",
        "applicability of rad"
    ],
    "Agile development model": [
        "agile development model",
        "agile model"
    ],
    "Extreme Programming": [
        "extreme programming",
        "xp model"
    ],
    "Scrum": [
        "scrum"
    ],
    "Spiral model": [
        "spiral model"
    ],
    "Changing Nature of Software": [
        "changing nature of software"
    ]
}


# COMBINE ALL PDF PAGES
def combine_pages(pages):
    combined = ""
    page_ranges = []

    for page in pages:
        start = len(combined)
        combined += page["text"] + "\n\n"
        end = len(combined)

        page_ranges.append({
            "page": page["page"],
            "start": start,
            "end": end
        })

    return combined, page_ranges


# FIND COMPLETE TOPIC
def find_topic(question, pages):

    question_lower = question.lower()
    selected_heading = None

    for heading, variations in ALIASES.items():
        if any(v in question_lower for v in variations):
            selected_heading = heading
            break

    if not selected_heading:
        return None

    combined, page_ranges = combine_pages(pages)

    heading_pattern = re.compile(
        r"(?im)^[ \t]*"
        + re.escape(selected_heading)
        + r"[ \t]*:?[ \t]*$"
    )

    match = heading_pattern.search(combined)

    if not match:
        return None

    start = match.start()
    next_start = len(combined)

    for heading in HEADINGS:
        if heading == selected_heading:
            continue

        pattern = re.compile(
            r"(?im)^[ \t]*"
            + re.escape(heading)
            + r"[ \t]*:?[ \t]*$"
        )

        for next_match in pattern.finditer(combined, match.end()):
            if next_match.start() < next_start:
                next_start = next_match.start()
                break

    answer_text = combined[start:next_start].strip()

    source_pages = []

    for item in page_ranges:
        if item["start"] < next_start and item["end"] > start:
            source_pages.append(item["page"])

    if not answer_text:
        return None

    return {
        "text": answer_text,
        "pages": source_pages
    }


# CREATE SEMANTIC CHUNKS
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


# SEMANTIC SEARCH FALLBACK
def semantic_search(question, chunks):

    if not chunks:
        return None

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

    if not ranked or ranked[0]["score"] < 0.30:
        return None

    best_score = ranked[0]["score"]

    selected = [
        item for item in ranked
        if item["score"] >= best_score * 0.85
    ][:3]

    return {
        "text": "\n\n".join(item["text"] for item in selected),
        "pages": sorted(set(item["page"] for item in selected))
    }


# RETRIEVE ANSWER
def retrieve_answer(question, pages, chunks):

    topic_answer = find_topic(question, pages)

    if topic_answer:
        return topic_answer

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

    # PRESS ENTER TO SUBMIT
    with st.form(key="question_form"):

        question = st.text_input(
            "Enter your question:",
            placeholder="Explain the evolution of software engineering"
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
                    pages,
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
                    "The answer was not found in the uploaded document."
                )

else:
    st.info("Please upload a PDF to get started.")
