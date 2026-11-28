# CREMA-D emotion2vec+ evaluation

This is a self-contained zero-shot SER project. It evaluates the official
`iic/emotion2vec_plus_base` classifier on the 7,442 CREMA-D WAV files and does
not train on CREMA-D labels. The official classifier has nine outputs. The six
CREMA-D labels are evaluated directly, while `other`, `surprised`, and `<unk>`
are reported as `out_of_set` errors.

## Layout

```text
crema_d_ser/
  evaluate.py       batch evaluation and all report artifacts
  demo.py           Flask microphone/file web demo
  web/              browser UI
  requirements.txt
```

The dataset stays outside this project at `../data/CREMA-D/`. Existing
MER-Caption files and the original project entry points are not required.

## Full evaluation

Run from the repository root on the `survey` environment.

```bash
env PATH="$HOME/.conda/envs/survey/bin:/usr/bin:/bin" \
  "$HOME/.conda/envs/survey/bin/python" crema_d_ser/evaluate.py \
  --data-root data/CREMA-D \
  --output-dir outputs/cremad_eval \
  --device cuda:0 \
  --model-local-path "$HOME/.cache/modelscope/models/iic--emotion2vec_plus_base/snapshots/master" \
  --export-clips --top-n 20
```

The command writes `metrics_summary.json`, `metrics_summary.md`,
`predictions_detailed.jsonl`, `confusion_matrix.png`, `confusion_matrix.csv`,
`class_distribution.png`, `confidence_distribution.png`, and 20 high-confidence
correct/error acoustic clips under `outputs/cremad_eval/audit_clips/`.
Each prediction stores the source path, true/predicted label, all probabilities,
correctness, and a 1.5-second short-time RMS energy window for listening. This
window is acoustic evidence, not a model attention attribution.

Use `--limit 20` for a quick smoke test. The evaluator appends each prediction
as it finishes and resumes by default if a job is interrupted.

## Browser demo

On a GPU compute node, start the server with the cached model:

```bash
cd /share/home/yuan/speach2vec
env PATH="$HOME/.conda/envs/survey/bin:/usr/bin:/bin" \
  "$HOME/.conda/envs/survey/bin/python" crema_d_ser/demo.py \
  --device cuda:0 --port 8000 \
  --model-local-path "$HOME/.cache/modelscope/models/iic--emotion2vec_plus_base/snapshots/master"
```

Forward the port from your computer and open `http://localhost:8000`.
The page accepts a microphone or an audio file, shows the nine official
probabilities and a short-time energy plot, and rejects quiet/non-speech windows
with an explicit status instead of displaying a spurious emotion.

## Reproduced result

The current full run on CREMA-D contains 7,442 predictions. The official
model scored WAF 0.8670, WA 0.8671, UA 0.8700, and Macro-F1 0.8667.
