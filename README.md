<div align="center">

# Conversational AI for Misinformation Detection

**Evidence-Grounded Conversational Misinformation Detection for Indian Government Schemes**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Custom%20Transformer-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FAISS](https://img.shields.io/badge/FAISS-IndexFlatL2-0467DF)](https://github.com/facebookresearch/faiss)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-MiniLM%20%7C%20DeBERTa--v3-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

*Treating welfare-scheme misinformation detection as **evidence-grounded claim verification** rather than stylistic text classification.*

[Live Interactive Simulator](docs/index.html) &middot; [Architecture](#system-architecture) &middot; [Quickstart](#quickstart) &middot; [Benchmarks](#experimental-results) &middot; [Custom LLM](#custom-decoder-only-transformer)

</div>

---

## Why Conversational AI for Misinformation Detection?

Fraudulent SMS and social media messages about Indian government welfare and education schemes routinely copy official phrasing verbatim while subtly tampering with **a single figure** (e.g., `Rs 20,000` &rarr; `Rs 50,000`), **an eligibility group** (e.g., `minority` &rarr; `majority`, `undergraduate` &rarr; `postgraduate`), or injecting **phishing hooks** (OTP requests, WhatsApp registration links, upfront fees).

Pure stylistic classifiers (TF-IDF + Logistic Regression, embedding classifiers) achieve high scores on held-out splits because they learn *writing style*, yet fail completely when a legitimate announcement is edited by a single number or word. Meanwhile, standalone LLMs hallucinate policy details.

**Conversational AI for Misinformation Detection** solves this by separating **deterministic evidence judgment** from **natural-language explanation**:

1. **Dense Semantic Retrieval** (`all-MiniLM-L6-v2` 384-d embeddings + exact FAISS `IndexFlatL2`) fetches the nearest authoritative record from a curated 311-scheme knowledge base.
2. **Four Explicit Verification Signals** compare the claim against retrieved evidence:
   - **Indian-Normalized Numeric Consistency** (`1,10,000` / `1 10 000` &rarr; `110000`)
   - **Structured Attribute & Phishing/Scam-Bait Detection** (currency amounts, education tiers, 19+ scam patterns)
   - **Eligibility Group Verification** (strict word-boundary matching so `graduate` never false-matches `postgraduate`)
   - **Natural Language Inference Cross-Encoder** (`cross-encoder/nli-deberta-v3-base`, official record as premise vs. claim as hypothesis)
3. **Fail-Safe 7-Rule Decision Cascade (`R1` &rarr; `R7`)** maps retrieval distance, record label, and signals into an auditable `Genuine` or `Fake` verdict with an exact reason code.
4. **Custom 475,700-Parameter Decoder-Only Transformer** trained from scratch in PyTorch delivers a verdict-conditioned, guarded explanation.

---

## System Architecture

```mermaid
flowchart TD
    A["Input Message (SMS / Social Post)"] --> B["Preprocessing & Indian Number Normalization"]
    B --> C["MiniLM Encoder (all-MiniLM-L6-v2, 384-d)"]
    KB[("Scheme Knowledge Base\n311 Records: 161 Genuine, 150 Fake")] --> D["FAISS IndexFlatL2\nExact Top-k Retrieval (k=3)"]
    C --> D
    D --> E["Rank-1 Record r, Squared L2 Distance d, Label l(r)"]
    E --> S1["1. Numeric Mismatch Check"]
    E --> S2["2. Attribute & Scam-Bait Check"]
    E --> S3["3. Eligibility Group Check"]
    E --> S4["4. NLI Cross-Encoder\n(nli-deberta-v3-base)"]
    S1 & S2 & S3 & S4 --> F["Ordered Decision Cascade (Rules R1 - R7)"]
    F --> G["Auditable Verdict + Primary Reason Code"]
    G --> H["Custom 475.7K PyTorch Transformer\n(Verdict-Conditioned Guarded Explanation)"]
```

### Ordered Decision Cascade (`R1` &rarr; `R7`)

Every verdict is traceable to the first rule that fires. Rules `R1`&ndash;`R5` reject on negative evidence; `R6` is the sole accepting rule; `R7` enforces a fail-safe binary policy when positive support is not established.

| Rule | Condition | Rationale | Verdict |
| :--- | :--- | :--- | :--- |
| **R1** | Squared L2 distance `> 1.10` (`cos < 0.45`) | No sufficiently close official scheme exists in the knowledge base | **Fake** |
| **R2** | Matched record is labelled `Fake` | Claim is a near-copy of a known scam record | **Fake** |
| **R3** | Numeric mismatch detected | A figure in the claim does not appear in the official record | **Fake** |
| **R4** | Attribute, eligibility, or scam-bait mismatch | Education tier, currency amount, or phishing bait conflict | **Fake** |
| **R5** | NLI cross-encoder predicts `contradiction` | Official text semantically contradicts the claim | **Fake** |
| **R6** | NLI predicts `entailment` **OR** (`Genuine` &amp; `d < 0.70`) | Retrieved evidence supports the claim with zero mismatches | **Genuine** |
| **R7** | Fallback (otherwise) | Positive support not established under binary safety policy | **Fake** |

---

## Custom Decoder-Only Transformer

Built and trained from scratch in PyTorch (`src/scheme_verify/custom_llm.py`) using a character-level vocabulary (`V = 52`: 4 special tokens `PAD/UNK/BOS/EOS` + 48 characters) suited to the 311-record corpus:

| Component | Configuration | Parameters |
| :--- | :--- | ---: |
| Token Embedding | `52 x 128` | 6,656 |
| Learned Positional Embedding | `512 x 128` | 65,536 |
| Pre-Norm Decoder Blocks (&times;2) | 4-head causal self-attention, FFN 512, GELU | 396,544 |
| Final LayerNorm | `d_model = 128` | 256 |
| Language Modeling Head | `128 x 52 + 52` | 6,708 |
| **Total** | **AdamW + grad clip 1.0 + greedy decode** | **475,700** |

### Hyperparameter Tuning & Overfitting Study

Grid search across `batch_size in {64, 128, 512}` and `lr in {1e-3, 3e-4}` identified `BS=64, LR=1e-3` as fastest-converging (`loss = 0.6891` at 60 epochs). A 100-epoch train/validation split (248 train / 63 validation sequences) revealed validation loss reaching its minimum (`1.3008`) at epochs 40&ndash;50 before rising to `2.0234` at epoch 100 while training loss dropped to `0.2582`. The deployed checkpoint stops cleanly at **30 epochs** inside the pre-overfitting window.

<p align="center">
  <img src="assets/hyperparam_tuning_60ep.png" alt="Hyperparameter Grid Search Loss Curves" width="48%" />
  <img src="assets/train_val_loss.png" alt="Training vs Validation Loss Overfitting Study" width="48%" />
</p>

---

## Experimental Results

### 1. Prototype Evolution

| Prototype | Result / Observation | Design Takeaway |
| :--- | :--- | :--- |
| TF-IDF + Logistic Regression | 100% on 63-record held-out split | Detects scam style only; blind to altered numbers |
| BART-large-MNLI Zero-Shot | Known fake scored **93.5% Genuine** | Prompt-sensitive without authoritative evidence |
| MiniLM Embeddings + LR | 98.4% (62/63); tampered `"rs 20"` scored **74.9% Genuine** | Dense vectors miss single-figure tampering |
| RAG + TinyLlama (1.1B) | Repeated prompt without reasoning | Small off-the-shelf generators are unreliable verifiers |
| RAG + Flan-T5-large | Output single token `"Fake"` | No auditable justification |
| RAG + Llama 3 (Ollama) | Caught `Rs 50,000` vs `Rs 20,000` with reasons | Strong reasoning, but heavy external dependency |
| **Hybrid Evidence-Grounded Pipeline** | **100% (68/68)** tamper-robustness + **0.974** NLI contradiction on word swap | Auditable, deterministic judgment + guarded custom LLM |

### 2. Tamper-Robustness Benchmark (68 Claims)

Tested on 40 untouched official records (`Genuine`) and 28 digit-tampered records (`Fake`), achieving **1.00 Precision, 1.00 Recall, 1.00 F1-Score, and 100% Accuracy (68/68)** with zero false positives or false negatives.

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion Matrix - RAG Verification Pipeline" width="420" />
</p>

### 3. Qualitative Case Studies

- **Case 1 (Known Scam Copy):** *"prime minister announces free 10 gram gold coin ... register now on whatsapp"* &rarr; Matches `pm free gold coin scheme` (`Fake`). Even though NLI returns `entailment (0.997)`, **Rule R2** overrides and flags **Fake**.
- **Case 2 (Genuine Claim):** *"telangana minority students can avail of a scholarship of up to rs 20 lakh ... cm overseas scholarship scheme"* &rarr; No numeric/attribute mismatch, NLI `entailment (0.993)` &rarr; **Rule R6** verifies **Genuine**.
- **Case 3 (Single-Word Tampering):** Replacing `"minority"` with `"majority"` in Case 2 leaves all numbers intact, yet `nli-deberta-v3-base` fires `contradiction (0.974)` &rarr; **Rule R5** catches **Fake**.

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/conversational-ai-for-misinformation-detection.git
cd conversational-ai-for-misinformation-detection
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Interactive Web App (Streamlit)

```bash
streamlit run app.py
```

### 3. Verify Claims from the CLI

```bash
# Fast demo mode using the bundled sample dataset
python scripts/verify_cli.py --claim "odisha gopabandhu sikhya sahayata yojana provides annual assistance of rs 50,000 for ug and pg studies" --data data/sample_schemes.csv

# Full mode (after placing your 311-record dataset at data/final_dataset.csv)
python scripts/build_index.py --data data/final_dataset.csv --out artifacts/scheme_index.faiss
python scripts/train_custom_llm.py --data data/final_dataset.csv --out artifacts/custom_llm.pt
python scripts/verify_cli.py --interactive --data data/final_dataset.csv
```

### 4. Run Automated Tests

```bash
pytest -v
```

### 5. Deploy the Zero-Backend Interactive Simulator on GitHub Pages

The repository includes a self-contained browser simulator at `docs/index.html`. To publish it live:
1. Push this repository to GitHub.
2. Go to **Settings &rarr; Pages &rarr; Build and deployment**.
3. Set **Source** to **Deploy from a branch**, select `main` and folder `/docs`, and click **Save**.

---

## Repository Structure

```text
conversational-ai-for-misinformation-detection/
├── app.py                              # Interactive Streamlit verification dashboard
├── docs/
│   └── index.html                      # Live interactive browser simulator (GitHub Pages ready)
├── src/
│   └── scheme_verify/
│       ├── config.py                   # Model names, distance thresholds, hyperparameters
│       ├── retriever.py                # MiniLM encoder + FAISS IndexFlatL2 dense retriever
│       ├── signals.py                  # Numeric, attribute/scam-bait, eligibility & NLI checks
│       ├── custom_llm.py               # 475.7K PyTorch decoder-only Transformer + guarded explainer
│       ├── pipeline.py                 # Ordered R1-R7 decision cascade & structured output
│       └── evaluation.py               # Tamper-robustness benchmark builder & metrics
├── scripts/
│   ├── build_index.py                  # Build & persist FAISS index from CSV
│   ├── train_custom_llm.py             # Train custom Transformer (+ optional grid search)
│   ├── verify_cli.py                   # Single-claim or interactive terminal verifier
│   ├── run_eval.py                     # Reproduce 68-claim tamper-robustness evaluation
│   └── scrape_schemes.py               # Modular IBEF & GovtSchemes web scraper
├── tests/
│   └── test_signals.py                 # Unit tests for Indian number normalization, regexes & rules
├── data/
│   ├── README.md                       # Dataset schema & provenance documentation
│   └── sample_schemes.csv              # Grounded sample corpus for instant out-of-the-box demos
├── notebooks/                          # Organized research & experimentation notebooks
├── assets/                             # Experimental plots (loss curves, confusion matrix)
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

---

## Limitations & Roadmap

- **Evaluation Scope:** The 100% tamper-robustness score evaluates exact-retrieval numeric tampering; future benchmarks will incorporate paraphrased claims, unseen schemes, and real-world WhatsApp/Telegram forwards.
- **Multilingual & Code-Mixed Support:** Extending the retriever and NLI cross-encoder to XLM-R / IndicNLP for Hindi, regional scripts, and Hinglish claims.
- **Multi-Turn Conversational State:** Allowing follow-up citizen queries (*"Which amount is wrong?"*, *"Where do I apply?"*) grounded in the retrieved scheme record.
- **Three-Way Verdict (`Unverified`):** Separating out-of-knowledge-base schemes from confirmed fabrications.

---

## Authors & Supervision

- **Aadya** (`24UEC006`) &mdash; Department of Electronics and Communication Engineering, The LNM Institute of Information Technology (LNMIIT), Jaipur
- **Sonali** (`24UEC248`) &mdash; Department of Electronics and Communication Engineering, The LNM Institute of Information Technology (LNMIIT), Jaipur
- **Advisor:** Dr. Malika Acharya, Assistant Professor, Department of Communication and Computer Engineering, LNMIIT, Jaipur

---

## License

Released under the [MIT License](LICENSE).
