# 📡 AI-Powered Call Drop Analyzer 🤖

An intelligent agent that automates root cause analysis of call drops in telecom networks—transforming hours of manual log analysis into seconds.

---

## 🌟 The Problem: Hours of Manual Analysis

In telecom, every second of downtime or poor quality impacts customer satisfaction. When call drops spike, engineers must sift through massive log files—a slow, repetitive, and reactive process.

## ✨ The Solution: An Intelligent AI Agent

This project introduces a smart AI system based on **Retrieval-Augmented Generation (RAG)**. Instead of manual searching, engineers can ask questions in plain English and receive instant, actionable reports.

**Key Features:**
- 🗣️ **Natural Language Queries:** Ask questions like _"Why are call drops high in Hyderabad?"_
- 🧠 **Intelligent Analysis:** The AI retrieves the most relevant data and deduces root causes.
- 📋 **Automated Reporting:** Instantly generates clear, structured reports with observations, causes, and solutions.
- 🚀 **Drastic Time Reduction:** Cuts analysis time from hours to seconds.

---

## 🛠️ How It Works: The Technology Behind the Magic

This is more than a chatbot—it's a sophisticated RAG pipeline that empowers AI with knowledge and reasoning.

1. **📚 Knowledge Base Creation:**
    - Reads and understands telecom logs from `data/telecom_logs.csv`.
    - Uses `SentenceTransformers` to convert each log entry into a meaningful vector.
    - Stores vectors in a `ChromaDB` vector database for efficient, semantic search.

2. **🔍 The RAG Chain in Action:**
    - When you ask a question, the system finds the most relevant log entries.
    - These logs are injected into a prompt as context.
    - The `google/flan-t5-large` Large Language Model receives the context and your question.
    - The LLM generates a precise, formatted analysis.

---

## 💻 Technical Stack

- **Language:** Python 🐍
- **AI Framework:** LangChain 🦜🔗
- **LLM:** `google/flan-t5-large` via Hugging Face 🤗
- **Embeddings:** `all-MiniLM-L6-v2`
- **Vector DB:** ChromaDB 🎨
- **UI:** Streamlit 🎈

---

## 🚀 How to Run This Project

Follow these steps to get started on your local machine.

### Prerequisites

- Python 3.8+
- NVIDIA GPU recommended for best performance

### 1️⃣ Get the Project Files

- **If you received a `.zip` file:** Unzip it to your desired location.
- **If you are on GitHub:** Clone this repository:
    ```bash
    git clone https://github.com/DeepakUK17/call_drop_analyzer.git
    ```

### 2️⃣ Set Up Your Python Environment

Navigate to the project folder and create a virtual environment:

```bash
cd D:\call_drop_analyzer
python -m venv venv
```

Activate the environment (do this every time you work on the project):

- **Windows:**
    ```bash
    .\venv\Scripts\activate
    ```
- **macOS/Linux:**
    ```bash
    source venv/bin/activate
    ```

### 3️⃣ Install Dependencies

Install all required libraries:

```bash
pip install -r requirements.txt
```

### 4️⃣ Launch the Application! ✨

Start the Streamlit web server:

```bash
streamlit run app.py
```

> **First-Time Setup:**  
> The first run will download the `google/flan-t5-large` model (~3 GB). This may take a few minutes and only happens once.

**Access the App:**  
Your browser should open to [http://localhost:8501](http://localhost:8501). If not, navigate to that URL manually.

---
