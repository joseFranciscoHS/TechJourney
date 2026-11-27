# Day 09 facilitator

## Binomial MLE

L(p) = C(n,k) p^k (1-p)^{n-k}  
ℓ = const + k log p + (n-k) log(1-p)  
dℓ/dp = k/p - (n-k)/(1-p) = 0 ⇒ p̂ = k/n

## Bayes (example new numbers)

P(F)=1e-4, TPR=0.8, FPR=0.01 → P(F|+) ≈ 0.0079

## Algo

DFS depth: empty 0; single node 0 edges.  
Reverse list: prev/curr/next iterative; empty and single node.
