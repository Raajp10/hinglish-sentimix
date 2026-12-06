# Hinglish sentiment lab

A Gradio demo comparing seven fine-tuned sentiment models on the same Hinglish sentence. The interface includes a responsive green-and-cream layout, per-class probabilities, model agreement, and five clickable examples with hand-written English meanings.

Predictions come from the saved models. The examples' intended sentiment is a human interpretation, not a gold label from the test set. Custom sentences are classified without an English translation.

## Run locally

From the repository root, with your Python environment activated:

```bash
python -m pip install torch -r requirements.txt
python -m demo.app
```

Open http://127.0.0.1:7860 after the models finish loading. Initial startup can take several minutes. The UI was tested with Python 3.11 and Gradio 6.31.0.

On the original development machine, the convenience launcher also works:

```bash
./run_demo.sh
```

To make the launcher use your active environment explicitly:

```bash
PY="$(command -v python)" ./run_demo.sh
```

If port 7860 is already occupied:

```bash
python -m demo.app --port 7861
```

## Required model files

The trained model weights are **not included in GitHub**. Copy your saved model folders into `results/models/` before starting the app. Each folder must contain a Transformers-compatible sequence classification model and its tokenizer files, saved by the project's training pipeline with `--save_model`.

The full comparison uses these folders:

```text
results/models/
  hingmbert/
  hingbert/
  xlmr/
  ourbert/
  ourbert-tapt/
  mbert/
  indicbert/
```

The app loads whichever saved models are available and shows their actual count. It stops with a clear error if none are available. Keep `demo/style.css` alongside `demo/app.py`.

## Use the demo

Choose Praise, Criticism, Neutral, Sarcasm, or Complaint to compare an example immediately. For your own text, type a sentence and click **Compare models**. Editing the input clears the previous comparison; **Clear text** resets the input and results.

Highlighted cells indicate each model's highest class probability. Test F1 is the overall weighted score averaged across training runs; it is separate from the current sentence's probabilities. The sarcasm and complaint examples help demonstrate model limitations.

Uploading this source to GitHub does not start a public inference server. A hosted live demo additionally needs a running Python service and access to the trained weights.
