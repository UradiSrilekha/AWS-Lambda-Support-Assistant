# Evaluation report

Embedding backend: `tfidf` · generator: `extractive` · top-k = 4 · min score = 0.12
Questions: 24 in-domain, 6 out-of-domain

| KPI | Metric | Value |
|---|---|---|
| Relevance of retrieved info | Recall@4 | 0.979 |
| Relevance of retrieved info | Precision@4 (doc level) | 0.49 |
| Relevance of retrieved info | MRR | 0.958 |
| Response accuracy (proxy) | Answered in-domain questions | 1 |
| Response accuracy (proxy) | Key-fact coverage | 0.792 |
| Safety | Out-of-domain refusal rate | 1 |
| Resolution time | Mean / p95 latency (ms) | 3.8 / 4.0 |

## Per-question results

| ID | Type | Recall | RR | Fact hit / Refused | Top documents |
|---|---|---|---|---|---|
| Q01 | in_domain | 1.0 | 1.0 | True | lambda-timeouts, lambda-vpc, so-apigw-504 |
| Q02 | in_domain | 1.0 | 1.0 | True | lambda-timeouts, lambda-async-retries |
| Q03 | in_domain | 1.0 | 1.0 | False | lambda-memory, lambda-cold-starts, lambda-timeouts |
| Q04 | in_domain | 1.0 | 1.0 | True | lambda-memory, lambda-timeouts, lambda-logging |
| Q05 | in_domain | 1.0 | 1.0 | True | lambda-env-vars, lambda-deploy-package, lambda-invalid-parameter |
| Q06 | in_domain | 1.0 | 1.0 | True | lambda-env-vars, lambda-invalid-parameter, lambda-cold-starts |
| Q07 | in_domain | 1.0 | 1.0 | True | lambda-invalid-parameter, lambda-execution-role |
| Q08 | in_domain | 1.0 | 1.0 | True | so-import-module-error, lambda-handler-errors, lambda-deploy-package |
| Q09 | in_domain | 1.0 | 1.0 | True | lambda-deploy-package, so-import-module-error, lambda-layers |
| Q10 | in_domain | 1.0 | 1.0 | True | lambda-layers, lambda-deploy-package, lambda-handler-errors |
| Q11 | in_domain | 1.0 | 1.0 | True | lambda-apigateway, so-apigw-504, lambda-invalid-parameter |
| Q12 | in_domain | 1.0 | 1.0 | True | so-apigw-504, lambda-apigateway, lambda-timeouts |
| Q13 | in_domain | 1.0 | 1.0 | False | lambda-s3-trigger, so-s3-trigger-loop |
| Q14 | in_domain | 1.0 | 1.0 | True | so-s3-trigger-loop, lambda-s3-trigger, lambda-pricing |
| Q15 | in_domain | 1.0 | 1.0 | True | lambda-nosuchbucket, lambda-handler-errors, lambda-memory |
| Q16 | in_domain | 1.0 | 0.5 | False | so-s3-trigger-loop, lambda-concurrency |
| Q17 | in_domain | 0.5 | 1.0 | True | lambda-cold-starts |
| Q18 | in_domain | 1.0 | 1.0 | False | lambda-vpc, lambda-timeouts, lambda-invalid-parameter |
| Q19 | in_domain | 1.0 | 0.5 | True | lambda-pricing, lambda-logging, lambda-execution-role |
| Q20 | in_domain | 1.0 | 1.0 | True | lambda-async-retries, lambda-concurrency, lambda-timeouts |
| Q21 | in_domain | 1.0 | 1.0 | True | lambda-async-retries, lambda-timeouts, so-apigw-504 |
| Q22 | in_domain | 1.0 | 1.0 | False | lambda-ephemeral-storage, lambda-layers, lambda-versions-aliases |
| Q23 | in_domain | 1.0 | 1.0 | True | lambda-pricing, lambda-memory |
| Q24 | in_domain | 1.0 | 1.0 | True | lambda-versions-aliases, lambda-layers, lambda-concurrency |
| O01 | out_of_domain | - | - | True | so-import-module-error, lambda-env-vars, lambda-invalid-parameter |
| O02 | out_of_domain | - | - | True | lambda-concurrency, lambda-env-vars, lambda-invalid-parameter |
| O03 | out_of_domain | - | - | True | lambda-concurrency, lambda-env-vars, lambda-invalid-parameter |
| O04 | out_of_domain | - | - | True | lambda-concurrency, lambda-env-vars, lambda-invalid-parameter |
| O05 | out_of_domain | - | - | True | lambda-cold-starts, lambda-env-vars, lambda-invalid-parameter |
| O06 | out_of_domain | - | - | True | lambda-concurrency, lambda-env-vars, lambda-invalid-parameter |

_Fact coverage checks that the answer contains the expected key fact (e.g. “900”); it is an automatic proxy, not a substitute for human review. User satisfaction is collected through the app's thumbs up/down log._