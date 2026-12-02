# Results report (auto-generated)

**Data:** source=wands, products=42994, queries=480, judgments=233448, interactions=57123, users=3000, synthetic_interactions=True

## Ranking (test queries)
| Model | NDCG@10 | MRR | MAP | Recall@10 |
|---|---|---|---|---|
| bm25_baseline | 0.8226 | 0.9421 | 0.9001 | 0.0915 |
| dense_baseline | 0.7814 | 0.9598 | 0.9182 | 0.0992 |
| bm25_rewritten | 0.8315 | 0.9421 | 0.9037 | 0.0917 |
| ltr | 0.8787 | 0.9598 | 0.9270 | 0.0991 |

LTR NDCG@10 lift vs BM25: **6.8%** (95% CI 3.3 to 10.9). Ranker: lightgbm_lambdarank.

Relevance classifier: {'accuracy': 0.6909857609103774, 'macro_f1': 0.6656588477540378, 'majority_baseline_accuracy': 0.6669554920139792}

## Query rewriting (BM25 NDCG@10)
| Query variant | NDCG@10 |
|---|---|
| raw | 0.8226 |
| spell_corrected | 0.8315 |
| spell+synonyms | 0.8315 |

## Query classification
raw: {'accuracy': 0.36363636363636365, 'macro_f1': 0.19397285484242008, 'top3_acc': 0.48484848484848486}
rewritten: {'accuracy': 0.3939393939393939, 'macro_f1': 0.2159473523109887, 'top3_acc': 0.5303030303030303}
majority baseline acc: 0.0758

## Recommendations (leave-last-out)
| Model | Hit@10 | NDCG@10 |
|---|---|---|
| popularity | 0.0237 | 0.0120 |
| item_item_cf | 0.1290 | 0.0703 |

## Forecasting (12-week horizon)
| Model | MAPE % | RMSE |
|---|---|---|
| LightGBM | 19.1 | 10.4 |
| seasonal_naive | 19.8 | 10.6 |
| moving_avg_4w | 27.0 | 14.3 |

## Simulated offline A/B (BM25 vs LTR) - simulation, not real traffic
- ctr: 0.8168 -> 0.8402, lift 2.9% (95% CI 0.9 to 5.5), p=6.2e-10
- conversion: 0.2431 -> 0.2638, lift 8.5% (95% CI 3.3 to 14.2), p=2.1e-06