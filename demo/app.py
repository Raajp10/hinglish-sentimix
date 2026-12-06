"""Gradio demo: type a Hinglish sentence, see every saved model's prediction side by side.

Models are loaded from results/models/<name>/ (created by `--save_model`).
Run:  python -m demo.app        (add --share on Colab for a public link)
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import LABELS  # noqa: E402
from src.normalize import load_normalizer  # noqa: E402

MODEL_DIR = ROOT / "results" / "models"

# Hand-written demo sentences: expected sentiment is a human interpretation,
# not a gold label from the test set. Results are always computed by saved models.
EXAMPLES = [
    {"tag": "Praise", "text": "kya mast gaana hai, loved it 😍", "expected": "positive",
     "meaning": "What a great song, loved it!",
     "note": "A straightforward expression of praise."},
    {"tag": "Criticism", "text": "ye neta log sirf jhooth bolte hai, sharam karo", "expected": "negative",
     "meaning": "These politicians only tell lies. Shame on them.",
     "note": "An explicit expression of disapproval."},
    {"tag": "Neutral", "text": "kal subah 10 baje meeting hai office mein", "expected": "neutral",
     "meaning": "There is a meeting at the office tomorrow at 10 a.m.",
     "note": "A factual statement without an obvious sentiment."},
    {"tag": "Sarcasm", "text": "bahut badhiya, phir se train 5 ghante late hai 👏👏", "expected": "negative",
     "meaning": "Oh great, the train is five hours late again.",
     "note": "Positive words, negative intent. Does the model pick up the irony?"},
    {"tag": "Complaint", "text": "bhai delivery 3 din late aayi, worst service ever", "expected": "negative",
     "meaning": "The delivery arrived three days late. Worst service ever.",
     "note": "A complaint expressed across Hindi and English."},
]

# Display names and test weighted F1 (from results/tables/main_results.csv), best first.
INFO = {
    "hingmbert": ("HingMBERT", 74.0), "hingbert": ("HingBERT", 73.6), "xlmr": ("XLM-R", 70.9),
    "ourbert": ("Ours · Hinglish MLM", 70.4), "ourbert-tapt": ("Ours · TAPT", 69.2),
    "mbert": ("mBERT", 69.2), "indicbert": ("IndicBERT", 64.7),
}
CSS = (Path(__file__).with_name("style.css")).read_text()


def load_all():
    models = {}
    for d in sorted(p for p in MODEL_DIR.glob("*") if (p / "config.json").exists()):
        kw = {}  # saved dirs hold tokenizer.json (fast tokenizer) with the training settings baked in
        cfg = json.loads((d / "tokenizer_config.json").read_text()) if (d / "tokenizer_config.json").exists() else {}
        if isinstance(cfg.get("extra_special_tokens"), list):  # saved by a newer transformers; older ones need a dict
            kw["extra_special_tokens"] = {}
        tok = AutoTokenizer.from_pretrained(d, **kw)
        m = AutoModelForSequenceClassification.from_pretrained(d).eval()
        models[d.name] = (tok, m)
    if not models:
        raise SystemExit(f"No models in {MODEL_DIR}. Run sweep/train with --save_model first.")
    order = [k for k in INFO if k in models] + [k for k in models if k not in INFO]
    return {k: models[k] for k in order}


def example_for(text):
    return next((e for e in EXAMPLES if e["text"] == text.strip()), None)


def render_meaning(text):
    example = example_for(text)
    if example:
        return ("<div class='meaning'><span class='eyebrow'>English meaning</span>"
                f"<p>{html.escape(example['meaning'])}</p></div>")
    return ("<div class='meaning'><span class='eyebrow'>A little context</span>"
            "<p>Hindi in Roman script, mixed with English. Try your own sentence or choose an example below.</p></div>")


def render(text, results, expected=None, note=None, model_keys=None):
    """Render only measured probabilities; empty states never invent predictions."""
    ready = bool(text.strip() and results)
    head = ("<div class='results-heading'><div><span class='eyebrow'>The comparison</span>"
            "<h2>One sentence. Different perspectives.</h2></div>"
            f"<span class='live-label'><i></i>{'Results ready' if ready else 'Ready when you are'}</span></div>")
    head += "<p class='results-intro'>How each model reads the sentiment behind your words.</p>"
    rows = []
    entries = results if ready else [
        {"name": INFO.get(k, (k, None))[0], "f1": INFO.get(k, (k, None))[1]}
        for k in (model_keys if model_keys is not None else INFO)
    ]
    for r in entries:
        score = r.get("f1")
        score_text = f"{float(score):.1f} test F1" if score is not None and score != "–" else "Test F1 unavailable"
        cells = (f"<th scope='row'><span class='model-name'>{html.escape(r['name'])}</span>"
                 f"<span class='model-detail'>{score_text}</span></th>")
        for i, label in enumerate(LABELS):
            if ready:
                winner = label == r["pred"]
                cells += (f"<td><span class='probability {label if winner else ''}'>"
                          f"{r['probs'][i]:.0%}</span></td>")
            else:
                cells += "<td><span class='unavailable'>—</span></td>"
        if ready:
            label = r["pred"]
            cells += f"<td><span class='prediction {label}'><i></i>{label.capitalize()}</span></td>"
        else:
            cells += "<td><span class='pending'>Awaiting input</span></td>"
        rows.append(f"<tr>{cells}</tr>")
    table = ("<p class='scroll-hint'>Swipe to see all probabilities →</p>"
             "<div class='table-scroll' tabindex='0' role='region' aria-label='Model probability comparison'>"
             "<table class='model-table'><caption class='sr-only'>Model sentiment probabilities and predictions</caption>"
             "<thead><tr><th scope='col'>Model</th><th scope='col'>Negative</th><th scope='col'>Neutral</th>"
             "<th scope='col'>Positive</th><th scope='col'>Prediction</th></tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table></div>")
    if ready:
        votes = {lab: sum(r["pred"] == lab for r in results) for lab in LABELS}
        most = max(votes.values())
        leaders = [lab for lab, count in votes.items() if count == most]
        n = len(results)
        if len(leaders) > 1:
            verdict, detail = "No clear consensus", f"The leading sentiments are tied at {most} of {n} models."
        else:
            verdict = f"{most} of {n} models predict {leaders[0]}"
            detail = "All models agree on this sentence." if most == n else "The models read this sentence differently."
        summary = (f"<div class='consensus'><div class='consensus-icon' aria-hidden='true'>≋</div>"
                   f"<div><strong>{verdict}</strong><p>{detail}</p></div></div>")
        if expected:
            right = sum(r["pred"] == expected for r in results)
            summary += (f"<div class='interpretation'><span class='eyebrow'>Reading between the lines</span>"
                        f"<p><strong>Intended sentiment: {html.escape(expected)}.</strong> "
                        f"{right} of {n} models match. {html.escape(note or '')}</p></div>")
    else:
        summary = ("<div class='consensus'><div class='consensus-icon' aria-hidden='true'>↗</div>"
                   "<div><strong>Your next comparison starts here</strong>"
                   "<p>Choose an example or enter a sentence, then compare the models.</p></div></div>")
    foot = ("<p class='table-note'>Highlighted cells show each model’s top probability. "
            "Test F1 is the overall weighted score, averaged across training runs.</p>")
    return head + table + summary + foot


def build_demo(models, norm=None):
    import gradio as gr
    from functools import lru_cache, partial

    html_block = partial(gr.HTML, apply_default_css=False)

    @lru_cache(maxsize=32)
    @torch.no_grad()
    def predict(text):
        out = []
        for key, (tok, m) in models.items():
            inp = text.lower()
            if key.endswith("+norm") and norm:
                inp = norm(inp)
            p = torch.softmax(m(**tok(inp, return_tensors="pt", truncation=True, max_length=128)).logits, -1)[0].tolist()
            i = max(range(len(p)), key=p.__getitem__)
            name, f1 = INFO.get(key, (key, None))
            out.append({"name": name, "f1": f1, "pred": LABELS[i], "conf": p[i], "probs": p})
        return out

    def classify(text):
        if not text.strip():
            return render("", [], model_keys=models)
        example = example_for(text)
        return render(text, predict(text), example["expected"] if example else None,
                      example["note"] if example else None)

    initial = EXAMPLES[3]["text"]
    initial_results = classify(initial)
    with gr.Blocks(title="Hinglish · Sentiment lab", analytics_enabled=False, fill_width=True) as demo:
        html_block("<header class='masthead'><a class='wordmark' href='./' aria-label='Hinglish sentiment lab home'>"
                "<span class='brand-symbol' aria-hidden='true'>h<span>.</span></span>"
                "<span>Hinglish<span class='wordmark-sub'>SENTIMENT LAB</span></span></a>"
                "<div class='project-meta'>SemEval–2020 · SentiMix<span>CS 52570 / Group 7</span></div></header>")
        html_block("<section class='hero'><div><span class='eyebrow'>Lost in code-mixing?</span>"
                "<h1>Two languages. <br>One feeling<span class='accent'>.</span></h1>"
                "<p>Sentiment isn’t always lost in translation.<br>See how our models read between the languages.</p></div>"
                f"<div class='hero-aside'><span class='model-count'>{len(models):02d}</span>"
                "<span>fine-tuned models<br>one shared sentence</span></div></section>")
        with gr.Row(elem_id="workspace", equal_height=False):
            with gr.Column(scale=4, min_width=300, elem_id="input-panel"):
                html_block("<div class='input-heading'><span class='eyebrow'>01 / Your words</span>"
                        "<h2>A little Hindi. <br>A little English.</h2><p>A lot can live between the lines.</p></div>")
                box = gr.Textbox(value=initial, label="Hinglish sentence", lines=4, max_lines=6,
                                 placeholder="Write a Hinglish sentence…", elem_id="sentence", max_length=1000)
                meaning = html_block(render_meaning(initial), elem_id="meaning")
                html_block("<div class='example-heading'><span class='eyebrow'>Or try an example</span>"
                        "<span>Click to compare ↘</span></div>")
                with gr.Row(elem_id="examples"):
                    btns = [gr.Button(ex["tag"], size="sm", min_width=70, elem_classes="example-button") for ex in EXAMPLES]
                go = gr.Button("Compare models  ↗", variant="primary", elem_id="compare")
                with gr.Row(elem_id="input-bottom"):
                    html_block("<span class='input-hint'>Hindi + English. Your words.</span>")
                    clear = gr.Button("Clear text", size="sm", min_width=70, elem_id="clear")
            with gr.Column(scale=7, min_width=480, elem_id="results-panel"):
                out = html_block(initial_results, elem_id="out")
        html_block("<footer class='page-footer'><span>A study in language, context &amp; everything in between.</span>"
                "<span>Hinglish sentiment analysis <span class='footer-dot'>·</span> Group 7</span></footer>")

        events = dict(concurrency_limit=1, concurrency_id="inference", show_progress="minimal")
        go.click(classify, box, out, **events)
        box.submit(classify, box, out, **events)
        # User edits invalidate the previous result and the curated translation.
        box.input(lambda text: (render_meaning(text), render("", [], model_keys=models)), box, [meaning, out], queue=False)
        clear.click(lambda: ("", render_meaning(""), render("", [], model_keys=models)), None,
                    [box, meaning, out], **events)
        for button, example in zip(btns, EXAMPLES):
            def select(e=example):
                text = e["text"]
                return text, render_meaning(text), classify(text)
            button.click(select, None, [box, meaning, out], **events)
    return demo


def main():
    import gradio as gr

    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    models = load_all()
    try:
        norm = load_normalizer()
    except FileNotFoundError:
        norm = None
    demo = build_demo(models, norm)
    theme = gr.themes.Base(font=["Inter", "ui-sans-serif", "system-ui", "sans-serif"], primary_hue="emerald")
    demo.launch(share=a.share, server_port=a.port, css=CSS, theme=theme, footer_links=[])


if __name__ == "__main__":
    main()
