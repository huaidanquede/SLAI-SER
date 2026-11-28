"""Verify public CREMA-D results from committed artifacts using only the standard library."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMOTIONS = ('anger', 'disgust', 'fear', 'happy', 'neutral', 'sad')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def verify():
    config = json.loads((ROOT/'data/model_versions_parameters.json').read_bytes())
    for name, key in [('prompt.txt','prompt_sha256'), ('inference.jsonl','manifest_sha256')]:
        if hashlib.sha256((ROOT/'data'/name).read_bytes()).hexdigest() != config[key]:
            raise ValueError(f'Archived {name} hash mismatch')
    reference = {r['sample_id']: r for r in read_csv(ROOT.parents[2]/'data/cremad_eval_120_balanced/reference.csv')}
    if Counter(r['emotion'] for r in reference.values()) != dict.fromkeys(EMOTIONS, 20):
        raise ValueError('Expected 120 balanced reference rows')
    rows = [json.loads(line) for line in (ROOT/'data/predictions.jsonl').read_bytes().splitlines()]
    metrics = {r['model']: r for r in read_csv(ROOT/'tables/metrics.csv')}
    if len(rows) != 120*len(metrics) or {r['model'] for r in rows} != metrics.keys():
        raise ValueError('Model coverage mismatch')
    for model, scored in metrics.items():
        group = [r for r in rows if r['model'] == model]
        if len(group) != 120 or {r['sample_id'] for r in group} != reference.keys():
            raise ValueError(f'Sample coverage mismatch for {model}')
        for r in group:
            ref = reference[r['sample_id']]
            actual = (r['audio_sha256'], r['true_emotion'], r['true_intensity'], r['prompt_sha256'])
            expected = (ref['sha256'], ref['emotion'], ref['intensity'], config['prompt_sha256'])
            parsed = json.loads(r['raw_output'])
            output = {'emotion': r['pred_emotion'], 'intensity': r['pred_intensity'],
                      'confidence': r['confidence'], 'evidence': r['evidence']}
            if actual != expected or not r['valid_schema'] or not r['valid_json'] or parsed != output:
                raise ValueError(f'Input or output mismatch for {model} {r["sample_id"]}')
        cells = Counter((r['true_emotion'], r['pred_emotion']) for r in group)
        correct = sum(cells[e,e] for e in EMOTIONS)
        predictions = Counter(r['pred_emotion'] for r in group)
        macro_f1 = sum(2*cells[e,e]/(20+predictions[e]) for e in EMOTIONS)/6
        if (int(scored['valid_schema']) != len(group) or correct != int(scored['correct'])
                or not math.isclose(correct/120, float(scored['accuracy']))
                or not math.isclose(macro_f1, float(scored['macro_f1']))):
            raise ValueError(f'Metric mismatch for {model}')
        print(f'{model}: {len(group)}/120 valid, Accuracy {correct/120:.2%}, Macro-F1 {macro_f1:.2%}')


if __name__ == '__main__':
    verify()
