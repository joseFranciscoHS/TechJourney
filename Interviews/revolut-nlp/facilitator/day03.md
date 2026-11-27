# Day 03 facilitator

## Quality report must surface

- duplicate txn_id `t2`
- negative amount
- zero amount (policy)
- amount as string `"20"`
- null currency / inconsistent case `usd`

## Bayes

P(F)=0.001, P(+|F)=0.9, P(+|¬F)=0.05  
P(+) = 0.9*0.001 + 0.05*0.999 = 0.05085  
P(F|+) = 0.0009 / 0.05085 ≈ 0.0177 (~1.8%)

Base-rate mistake: treating P(+|F) as P(F|+).
