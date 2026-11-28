# CREMA-D zero-shot evaluation

Model: `/share/home/yuan/.cache/modelscope/models/iic--emotion2vec_plus_base/snapshots/master`
Samples: 7442

| Metric | Value |
|---|---:|
| WAF | 0.8670 |
| WA | 0.8671 |
| UA | 0.8700 |
| Macro-F1 | 0.8667 |

## Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| angry | 0.9025 | 0.9614 | 0.9310 | 1271 |
| disgusted | 0.9267 | 0.7962 | 0.8565 | 1271 |
| fearful | 0.9328 | 0.7317 | 0.8201 | 1271 |
| happy | 0.9460 | 0.9229 | 0.9343 | 1271 |
| neutral | 0.7537 | 0.9853 | 0.8541 | 1087 |
| sad | 0.7869 | 0.8222 | 0.8042 | 1271 |

## Scope

The official classifier is evaluated without CREMA-D fine-tuning. `out_of_set` predictions count as errors. Acoustic evidence is short-time RMS energy, not model attention.
