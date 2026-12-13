# Synthetic benchmark

Seed 7 · 10 pairs · 12 test events

Model | MPJPE (m) | PA-MPJPE (m) | tip RMSE (m) | peak MAE (s)
---|---:|---:|---:|---:
A | 0.08947 | 0.00148 | 0.22491 | 0.0050
B | 0.01953 | 0.00088 | 0.08406 | 0.0058
C | 0.06524 | 0.00129 | 0.13507 | 0.0075
D | 0.08917 | 0.00204 | 0.24597 | 0.0083
E | 0.03584 | 0.00303 | 0.07308 | 0.0058
F | 0.08902 | 0.00191 | 0.22633 | 0.0075
D+adapter | 0.02106 | 0.00175 | 0.11428 | 0.0083

PA removes global rotation, translation and scale. Shoulder fixed.
Simultaneous coverage 75.0% (nominal 90%). Spike AUROC 1.000.

## Fusion MPJPE

Sensor | m | relative to worst
---|---:|---
tag | 0.09571 | ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇
watch | 0.09171 | ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇
vision | 0.04156 | ▇▇▇▇▇▇▇▇▇
muscle | 0.07981 | ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇
foot | 0.06967 | ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇
all | 0.03584 | ▇▇▇▇▇▇▇

## Frozen D backbone

Pairs | MPJPE (m)
---:|---:
0 | 0.08917
10 | 0.02106
20 | 0.01981
50 | 0.02079
100 | 0.02131
200 | 0.02094
500 | 0.02083

Uncorrected retrieval MPJPE (m): 0.029783922408735324
Independent simulated sweep. Interval fitting uses another 19 paired events.
All runs use one held-out simulated athlete. No physical validation.
