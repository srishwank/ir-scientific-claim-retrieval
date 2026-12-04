| System | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---|---|---|---|
| BM25 | 0.5907 | 0.6411 | 0.4654 | 0.5240 |
| Dense, zero-shot bge-base | 0.5379 | 0.6000 | 0.4440 | 0.5074 |
| Dense, fine-tuned bge-base | 0.5864 | 0.6517 | 0.5277 | 0.6030 |
| BM25 + zero-shot dense (weighted) | 0.6407 | 0.6898 | 0.5180 | 0.5769 |
| BM25 + fine-tuned dense (RRF) | 0.6307 | 0.6917 | 0.5339 | 0.6037 |
| BM25 + fine-tuned dense (weighted) | 0.6679 | 0.7220 | 0.5781 | 0.6444 |
| BM25 + fine-tuned dense + cross-encoder (final) | 0.6814 | 0.7341 | 0.5968 | 0.6589 |
