# Slides — Lost in Code-Mixing? (12 slides, ~10 min)

Figures are in `results/figures/`. Numbers match `docs/report.md`.

**1. Title**
Lost in Code-Mixing? Benchmarking Multilingual Transformers on Hinglish Sentiment Analysis
Group 7 — Raaj Patel, Amartya Mishra · CS 52570

**2. Problem**
- Hinglish = Hindi in Roman script + English, mixed inside a sentence
- Example: "haters will hate but jitega to modi hi 😂😂" → positive
- No standard spelling (nahi / nhi / nahin); multilingual models saw Hindi in Devanagari
- Questions: best model? where does it fail? does normalization help? does Hinglish pre-training explain the lead?

**3. Dataset + leakage finding**
- SemEval-2020 SentiMix Hinglish, 3 classes
- 2,783 train tweets also in val/test, + 132 duplicates → removed
- Final 12,204 / 3,000 / 3,000; CMI from word-level language tags

**4. Models & protocol**
- TF-IDF (word 1–2 + char 2–5) + LR · mBERT · XLM-R · IndicBERT · HingBERT · HingMBERT · our 2 MLM models
- LR {1,2,3,5}e-5 × ≤4 epochs on val → best × 3 seeds → test once
- Weighted F1; paired bootstrap CI

**5. Results** — `main_results.png`
- HingMBERT 74.0 ± 0.2, HingBERT 73.6 (goal ≥70 ✔; official baseline 65.4; best 2020 75.0)
- XLM-R 70.9 > mBERT 69.2 > TF-IDF 68.0 > IndicBERT 64.7
- Test 6–9 pts above val for every model (different collection batches)

**6. Code-mixing: the surprise** — `f1_by_cmi.png` + `label_by_cmi.png`
- Every model scores highest on heavily mixed tweets (HingMBERT 73.6 mono → 77.1 high)
- Why: high-CMI tweets are 42% positive, only 20% negative → easier label mix

**7. Neutral vs negative** — `confusion_matrices.png`
- Neutral F1 54.5–67.0 vs 67–80 for other classes
- 20–25% of neutral → negative (32% IndicBERT); political tweets with harsh words

**8. Manual error review (100 of 773 HingMBERT errors)** — `error_categories.png`
- Label noise 19 · neutral/negative boundary 19 · sarcasm 18 · political context 17 · spelling 7
- Example: "haye ab mirchi lgi jnab ko 😂😂 … project delivery bohat achi hai" (positive → predicted negative)

**9. Spelling normalization**
- IndicBERT +2.7 (CI [0.5, 2.8]), std 2.5 → 0.7
- mBERT +0.7, TF-IDF +0.4: CI includes 0 → subwords/char n-grams already handle spelling

**10. Our own Hinglish BERT**
- mBERT + MLM: TAPT 12k tweets → +0.0; 55k tweets → +1.2 (70.4); HingMBERT 52.9M → +4.8
- Perplexity on SentiMix val: 342 → 41 → 25
- Closes ~25% of the gap → the lead comes from large-scale Hinglish pre-training

**11. Demo + recommendation**
- Live Gradio demo: `python -m demo.app` (type a Hinglish tweet, compare models)
- Use HingMBERT/HingBERT; XLM-R if not available; always report a char-n-gram TF-IDF baseline

**12. Limitations & Q&A**
- One tweet dataset, noisy labels, leakage → not leaderboard-comparable, 3 seeds, no LLM comparison
- Questions?
