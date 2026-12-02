# Results report (auto-generated)

**Data:** source=demo, products=6000, queries=800, judgments=33226, interactions=113888, users=6000, synthetic_interactions=True

## Ranking (test queries)
| Model | NDCG@10 | MRR | MAP | Recall@10 |
|---|---|---|---|---|
| bm25_baseline | 0.9294 | 0.9705 | 0.9424 | 0.8821 |
| dense_baseline | 0.8197 | 0.9523 | 0.8345 | 0.7082 |
| bm25_rewritten | 0.9510 | 1.0000 | 0.9633 | 0.9018 |
| ltr | 0.9812 | 1.0000 | 0.9737 | 0.9201 |

LTR NDCG@10 lift vs BM25: **5.6%** (95% CI 3.5 to 8.0). Ranker: lightgbm_lambdarank.

Relevance classifier: {'accuracy': 0.8435344827586206, 'macro_f1': 0.8383586952722865, 'majority_baseline_accuracy': 0.4545258620689655}

## Query rewriting (BM25 NDCG@10)
| Query variant | NDCG@10 |
|---|---|
| raw | 0.9294 |
| spell_corrected | 0.9324 |
| spell+synonyms | 0.9510 |

## Query classification
raw: {'accuracy': 1.0, 'macro_f1': 1.0, 'top3_acc': 1.0}
rewritten: {'accuracy': 1.0, 'macro_f1': 1.0, 'top3_acc': 1.0}
majority baseline acc: 0.0893

## Recommendations (leave-last-out)
| Model | Hit@10 | NDCG@10 |
|---|---|---|
| popularity | 0.0172 | 0.0078 |
| item_item_cf | 0.0728 | 0.0401 |

## Forecasting (12-week horizon)
| Model | MAPE % | RMSE |
|---|---|---|
| LightGBM | 24.3 | 20.4 |
| seasonal_naive | 21.6 | 10.9 |
| moving_avg_4w | 77.6 | 38.8 |

## Simulated offline A/B (BM25 vs LTR) - simulation, not real traffic
- ctr: 0.9076 -> 0.9233, lift 1.7% (95% CI 0.8 to 2.9), p=2e-13
- conversion: 0.3343 -> 0.3478, lift 4.0% (95% CI 0.9 to 7.9), p=0.00022