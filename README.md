# CyberScan AI
Offline prototype for cybercrime complaint triage across **English, Telugu, and Hindi**, combining Tesseract/RapidOCR extraction, a hybrid TF-IDF + LogisticRegression classifier, and a fine-tuned local Ollama `cyberscan-qwen3b` (`Qwen2.5-3B`) model for attack classification, semantic proof extraction, and case summarization. Not a forensic determination.

## Windows setup
Install Python 3.11+ (tested on 3.13) and Tesseract for Windows (https://github.com/UB-Mannheim/tesseract/wiki). In PowerShell, from this folder:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Open http://localhost:8501. Local `tessdata/` includes `eng`, `tel`, `hin`, and `osd` traineddata files.

### Optional local LLM (`cyberscan-qwen3b` via Ollama)
To enable AI attack classification, semantic proof extraction, and case summaries:
1. Install Ollama (https://ollama.com) and pull `qwen2.5:3b` (or supply your LoRA-tuned `.gguf` referenced in `Modelfile` — `.gguf` weights are excluded from Git via `.gitignore` due to GitHub's 100 MB file limit).
2. Create the Ollama model:
   ```powershell
   ollama create cyberscan-qwen3b -f Modelfile
   ```
   Fine-tuning ChatML examples are included in `finetune_qwen.jsonl`.

## Architecture
- `app.py` & `.streamlit/config.toml`: Streamlit UI (upload PDF/image, paste text, or built-in samples), OCR language selector (`eng+tel+hin`), proof highlighting, calculated financial loss, and JSON/TXT report exports.
- `analyzer.py`: PDF text extraction (`pypdf` / `PyMuPDF`), OpenCV preprocessing, multi-language Tesseract OCR (`RapidOCR` fallback), secret redaction, regex entity extraction, currency-aware financial loss calculation, and hybrid ML + Ollama classification.
- `train.py`: Generates `dataset.csv`, trains `model.joblib` (`FeatureUnion` of word + char TF-IDF + `LogisticRegression`), and writes `metrics.json`.

## Evaluation and limitations
`dataset.csv` contains 5,424 synthetic rows across 12 cyberattack classes (34 disjoint scenario families per class across English, Telugu, and Hindi; 4,176 train / 624 validation / 624 test). Validation accuracy is `93.91%` (macro F1 `0.9359`) and test accuracy is `96.79%` (macro F1 `0.9673`). Scores and LLM summaries are triage aids, not forensic determinations; always review extracted data and reports before official filing.
