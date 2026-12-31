
# 📚 AI Document Question-Answering Assistant

An AI-powered application that allows users to upload PDF documents and ask questions based on their content.

## 🚀 Project Overview

The AI Document Question-Answering Assistant extracts text from uploaded PDF files and retrieves relevant information based on the user's questions.

It helps users find information from lengthy documents quickly and easily.

## ✨ Features

- Upload PDF documents.
- Extract text from PDF files.
- Ask questions about uploaded documents.
- Retrieve relevant passages using semantic similarity.
- Display source page numbers.
- Simple and interactive Streamlit interface.

## 🛠️ Technologies Used

- Python
- Streamlit
- PyPDF
- Sentence Transformers
- Scikit-learn
- Transformers

## ⚙️ How It Works

1. Upload a PDF document.
2. Extract text from the document.
3. Divide the extracted text into smaller chunks.
4. Convert text into embeddings using Sentence Transformers.
5. Compare the question with document content using cosine similarity.
6. Display relevant passages and their page numbers.

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Kasusravani-code/AI-Document-QA-Assistant.git
```

### 2. Open the project folder

```bash
cd AI-Document-QA-Assistant
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

## 📂 Project Structure

```text
AI-Document-QA-Assistant/
│
├── app.py
├── requirements.txt
└── README.md
```

## 🎯 Project Objective

To build a document-based question-answering application that makes information retrieval from PDF documents easier and faster.

## 👩‍💻 Developed By

Sravani

AI/ML Engineering Student
