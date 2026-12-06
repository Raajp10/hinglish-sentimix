# Lost in Code-Mixing? Benchmarking Multilingual Transformers on Hinglish Sentiment

CS 52570 (NLP), Purdue University Northwest, Group 7: Raaj Patel, Amartya Mishra.

Benchmarks TF-IDF+LR, mBERT, XLM-R, IndicBERT, HingBERT and HingMBERT (plus our own continued-pretraining mBERT) on SemEval-2020 Task 9 (SentiMix Hinglish),
with error analysis by Code-Mixing Index, length and class, plus a spelling-normalization experiment.

## Quickstart
```bash
pip install torch -r requirements.txt
python -m src.prepare        # clean data, dedupe leakage, CMI
python -m src.normalize      # build spelling-normalization dictionary
python -m src.baseline       # TF-IDF + LR (CPU, ~1 min)
python -m src.baseline --normalize
```
GPU part: open `notebooks/run_gpu.ipynb` in Colab (T4) or Kaggle and run all cells (~3 h total, resumable). Or:
```bash
python -m src.sweep --models mbert xlmr indicbert hingbert --save_model
python -m src.sweep --models <weakest> --stage final --norm_models <weakest>
python -m src.analyze
```
Demo: `./run_demo.sh` (or `python -m demo.app`; needs torch, transformers, gradio, sentencepiece and models in `results/models/`; first load of 7 models can take several minutes). See [demo setup and usage](demo/README.md).

## Protocol
- Splits: official train / validation / test. 2,783 train tweets duplicated in val/test (or within train) are removed →
  12,204 / 3,000 / 3,000.
- Tuning on validation only: LR ∈ {1, 2, 3, 5}e-5, up to 4 epochs, seed 42. Best config re-run with seeds 42/43/44, mean ± std on test.
- Metrics: weighted F1 (official), macro F1, per-class F1. Normalization Δ with a paired bootstrap 95% CI.

## Results (test weighted F1, mean ± std over seeds 42/43/44)

| Model | Test wF1 | Val wF1 |
|---|---|---|
| TF-IDF + LR | 68.0 | 61.8 |
| mBERT | 69.2 ± 0.5 | 61.4 |
| XLM-R | 70.9 ± 0.3 | 62.4 |
| IndicBERT | 64.7 ± 2.5 | 58.1 |
| IndicBERT + norm | 67.4 ± 0.7 | 60.1 |
| HingBERT | 73.6 ± 0.6 | 66.2 |
| Ours: mBERT + Hinglish MLM (55k tweets) | 70.4 ± 0.3 | 63.1 |
| **HingMBERT (L3Cube)** | **74.0 ± 0.2** | 66.2 |

Official SentiMix mBERT baseline 65.4; best 2020 system 75.0. Full table: `results/tables/main_results.md`;
figures: `results/figures/`; report: `docs/report.md`; slides: `docs/slides.md`.

Key findings: Hinglish-pretrained models lead by ~3 points; every model does *better* on heavily code-mixed
tweets (they are mostly positive); neutral vs negative is the main confusion; normalization only helps the
weakest model (IndicBERT +2.7, 95% CI [0.5, 2.8]); our 55k-tweet MLM closes ~25% of the mBERT→HingMBERT gap.

Our own Hinglish BERT: `notebooks/run_ourbert.ipynb` (`python -m src.mlm_pretrain`).
Extra figure: `python scripts/label_by_cmi.py`.

## Layout
See `CLAUDE.md`.

## Data
SentiMix (Patwa et al., 2020), CC BY 4.0. See `data/README.md`.
