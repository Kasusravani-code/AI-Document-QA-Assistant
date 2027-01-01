
# 📚 AI Document Question-Answering Assistant

An AI-powered application that allows users to upload PDF documents and ask questions based on their content. The application retrieves relevant information from the uploaded document and displays the matching passages along with their source page numbers.

## 🚀 Features

- **PDF Upload:** Upload PDF documents easily.
- **Text Extraction:** Extract text from PDF pages.
- **Text Cleaning:** Clean extracted text for better processing.
- **Topic-Based Retrieval:** Identify relevant information using predefined topic headings and aliases.
- **Semantic Search:** Find relevant information using AI embeddings.
- **Question Answering:** Ask questions about the uploaded PDF and retrieve relevant passages.
- **Source References:** Display the page numbers from which information is retrieved.
- **Enter-to-Submit:** Press Enter to submit questions.
- **Extracted Text Preview:** View the extracted PDF content.

## 🛠️ Technologies Used

- Python
- Streamlit
- pypdf
- Sentence Transformers
- scikit-learn
- Regular Expressions (re)

## ⚙️ How It Works

1. The user uploads a PDF document.
2. pypdf extracts text from the PDF pages.
3. The extracted text is cleaned and divided into smaller chunks.
4. The application checks for matching predefined topics.
5. If no topic matches, semantic search identifies relevant text passages.
6. The most relevant retrieved passages are displayed along with their source page numbers.

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/Kasusravani-code/AI-Document-QA-Assistant.git
cd AI-Document-QA-Assistant
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal to use the application.

## 📁 Project Structure

```text
AI-Document-QA-Assistant/
│
├── app.py
├── requirements.txt
└── README.md
```

## 🎯 Project Objective

The main objective of this project is to make information retrieval from PDF documents easier and faster using Python and AI-based semantic search techniques.

It helps users find relevant information without manually searching through every page of a document.

## 👩‍💻 Developed By

**Sravani Kasu**

B.Tech – Artificial Intelligence and Machine Learning

## 🔮 Future Improvements

- Extract and display images and diagrams from PDFs.
- Improve PDF text extraction accuracy.
- Support multiple PDF documents.
- Generate more natural answers using Large Language Models (LLMs).
- Add a chat history feature.
