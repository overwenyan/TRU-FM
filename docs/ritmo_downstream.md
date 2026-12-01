# TRU-FM downstream: RITMO LSI prediction

This repository treats prediction time `t` as the anchor for every example:

\[
X_t = [t-W,t], \qquad
y_{t,l} = \mathbb{1}\{\mathrm{LSI}_l \text{ occurs in }(t,t+15\text{ min}]\}.
\]

The five labels are invasive airway, blood products, chest decompression,
surgery, and vaso/cardioactive medication. Each TRU-FM encoder call receives
1,024 samples (about 4.27 seconds at 240 Hz) from ECG2 and PPG. The downstream
head aggregates multiple encoder-segment embeddings.

## Stage 1: first look

- Input: the first five minutes, represented by 70 full non-overlapping
  encoder segments.
- Target interval: after the input through four hours after admission,
  `(5 min, 4 h]` under the admission-aligned default.
- Outputs: five occurrence logits and five rankings over consecutive 15-minute
  bins. There are 16 output bins; the final bin is ten minutes long.
- Score: 50% normalized average precision for occurrence and 50% normalized
  mean reciprocal rank for temporal localization.

An event exactly at five minutes belongs to the observed input and is not a
target. An event exactly at a temporal-bin endpoint belongs to the bin ending
at that endpoint.

## Stage 2: continuous alert

- At prediction time `t`, input is `[t-30 s, t]`, represented by seven full
  non-overlapping encoder segments.
- The label is positive when an LSI occurs in `(t, t+15 min]`.
- Predictions are generated every 30 seconds. Evaluation uses `t=30 s`,
  `t=60 s`, and then every five minutes through four hours or case end.
- If label `l` occurred in `(t-15 min, t]`, only that label is excluded from
  scoring at `t`; the other four labels remain eligible.
- Normalized average precision is reported across labels and the admission-time
  strata 0–30 minutes, 30–60 minutes, 1–2 hours, and 2–4 hours.

The exact normalization formulas for average precision and mean reciprocal
rank should be implemented only from the official scorer or an explicit
formula. The task definition here fixes sample construction and tensor shapes
without guessing those formulas.

## Explicit non-primary extension

A 15-minute warning gap followed by a 30-minute target window (`K=15 min`,
`H=30 min`) is not the primary RITMO definition. If evaluated later, it should
use a separate extension config and should never replace the Stage 2 interval
above.
