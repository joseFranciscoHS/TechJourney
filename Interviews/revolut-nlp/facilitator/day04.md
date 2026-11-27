# Day 04 facilitator

## Pipeline smell test

Prefer: clean → dedupe → FX → aggregate → join users. Each step a function.

## ML answers (short)

- High bias: underfit, both train/test poor. High variance: train great, test poor.
- L1 sparse; L2 shrinks all. Prefer L1 when many noisy features.
- Rare fraud: PR-AUC / precision@k / recall at fixed precision; accuracy misleading.
- `hours_until_chargeback` is label leakage (uses future).
