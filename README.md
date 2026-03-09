# 📄 RAG PDF Text Summarizer

A modular Python NLP pipeline that automatically summarizes PDF documents using:
- **NLTK** — sentence tokenization & stopword removal
- **spaCy** — lemmatization
- **scikit-learn** — TF-IDF vectorization & cosine similarity retrieval
- **OpenAI ChatGPT** — abstractive summary generation (RAG pipeline)
- **ROUGE** — evaluation metrics

---

## 🗂️ Project Structure

```
Text Summariser/
├── pdf_loader.py       # PDF text extraction (pdfplumber)
├── preprocessing.py    # NLTK + spaCy preprocessing & chunking
├── rag_pipeline.py     # TF-IDF index + cosine similarity retrieval
├── summarizer.py       # OpenAI ChatGPT summarization
├── evaluation.py       # ROUGE-1, ROUGE-2, ROUGE-L evaluation
├── main.py             # Pipeline orchestration (entry point)
├── requirements.txt    # All dependencies
└── README.md           # This file
```

---

## ⚙️ Setup Instructions

### 1. Create a virtual environment (recommended)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Python dependencies

```powershell
pip install -r requirements.txt
```

### 3. Download the spaCy English language model

```powershell
python -m spacy download en_core_web_sm
```

### 4. Download NLTK data (auto-downloaded on first run, or manually)

```powershell
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

### 5. Set your OpenAI API Key

You need an API key from [platform.openai.com](https://platform.openai.com/api-keys).

**PowerShell (Windows):**
```powershell
$env:OPENAI_API_KEY = "your-api-key-here"
```

**Command Prompt (Windows):**
```cmd
set OPENAI_API_KEY=your-api-key-here
```

**Linux / macOS:**
```bash
export OPENAI_API_KEY="your-api-key-here"
```

> [!TIP]
> To persist the key across sessions, add it to your system environment variables
> or use a `.env` file with `python-dotenv`.

---

## 🚀 Running the Pipeline

```powershell
python main.py <path_to_pdf>
```

**Examples:**

```powershell
# Basic usage with defaults
python main.py report.pdf

# Custom retrieval query
python main.py report.pdf --query "What are the key findings and conclusions?"

# Retrieve 7 chunks, use GPT-4o model
python main.py report.pdf --topk 7 --model gpt-4o

# All options
python main.py report.pdf --topk 5 --chunk-size 250 --model gpt-3.5-turbo
```

### CLI Options

| Option | Default | Description |
|---|---|---|
| `pdf_path` | *(required)* | Path to the PDF file |
| `--query` | *"Summarize the main ideas..."* | Retrieval query for TF-IDF search |
| `--topk` | `5` | Number of top chunks to retrieve |
| `--chunk-size` | `250` | Target words per text chunk |
| `--model` | `gpt-3.5-turbo` | OpenAI model (`gpt-3.5-turbo`, `gpt-4o`, etc.) |

---

## 🔄 Pipeline Flow

```
PDF Upload
    │
    ▼
Text Extraction       (pdfplumber)
    │
    ▼
Text Cleaning         (regex normalization)
    │
    ▼
Sentence Tokenization (NLTK punkt)
    │
    ▼
Stopword Removal      (NLTK stopwords)
    │
    ▼
Lemmatization         (spaCy en_core_web_sm)
    │
    ▼
Text Chunking         (~250 words/chunk)
    │
    ▼
TF-IDF Vectorization  (scikit-learn)
    │
    ▼
Cosine Similarity     → Top-K Chunks Retrieved
    │
    ▼
Context Building      (concatenate retrieved chunks)
    │
    ▼
ChatGPT Summarization (OpenAI API)
    │
    ▼
ROUGE Evaluation      (ROUGE-1, ROUGE-2, ROUGE-L)
    │
    ▼
Output Display
```

---

## 📊 Sample Output

```
████████████████████████████████████████████████████████████
  RETRIEVED DOCUMENT CHUNKS
████████████████████████████████████████████████████████████

── Rank 1  |  Chunk #3  |  Similarity: 0.4821 ──
  The study introduces a novel approach to ...

████████████████████████████████████████████████████████████
  GENERATED SUMMARY (OpenAI ChatGPT)
████████████████████████████████████████████████████████████

  The document presents a comprehensive analysis of ...

═══════════════════════════════════════════════════════
  ROUGE EVALUATION SCORES
═══════════════════════════════════════════════════════
  Metric        Precision     Recall         F1
───────────────────────────────────────────────────────
  ROUGE1           0.4521     0.3812     0.4134
  ROUGE2           0.1923     0.1612     0.1752
  ROUGEL           0.3871     0.3256     0.3537
═══════════════════════════════════════════════════════
```

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `pdfplumber` | PDF text extraction |
| `nltk` | Sentence tokenization, stopwords |
| `spacy` | Lemmatization (en_core_web_sm) |
| `scikit-learn` | TF-IDF vectorization, cosine similarity |
| `openai >= 1.0.0` | ChatGPT API integration |
| `rouge-score` | ROUGE evaluation metrics |
| `numpy` | Numerical operations |

---

## 🛠️ Troubleshooting

| Issue | Fix |
|---|---|
| `OPENAI_API_KEY not set` | Set the env variable (see Setup step 5) |
| `spaCy model not found` | Run `python -m spacy download en_core_web_sm` |
| `No text extracted from PDF` | PDF may be scanned/image-based — use OCR tools first |
| `openai.AuthenticationError` | Check your API key is valid and has credits |
| Low ROUGE scores | Try `--topk 7` or `--chunk-size 200` for more coverage |

---

## 📝 Notes

- ROUGE scores are computed against the **full document text** as the reference, so scores will typically be in the range 0.2–0.5 for abstractive summaries — this is normal and expected.
- For higher quality summaries, use `--model gpt-4o` (higher cost).
- The pipeline works best with text-based PDFs; scanned/image PDFs require a separate OCR step (e.g., `pytesseract`).
