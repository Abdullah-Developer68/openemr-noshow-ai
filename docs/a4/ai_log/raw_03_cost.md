## Cost per 1,000 predictions

| Option | Marginal cost per 1,000 | Fully loaded at 30k predictions/month |
|---|---|---|
| (a) LightGBM on the clinic server | about $0.00001 | about $2.67 (assumes $80/month server) |
| (b) GPT-4o API | about $0.95 | about $0.95 |

At the margin, the local model is roughly 100,000 times cheaper. Whether it is cheaper overall depends on volume and on how much of the server's cost you assign to this model.

## (a) LightGBM on a local CPU core

- Compute per 1,000 predictions: 1,000 × 0.66 ms = 660 ms = 0.66 CPU-seconds, or 0.000183 core-hours.
- At a cloud vCPU rate of about $0.04 per vCPU-hour: 0.000183 × $0.04 ≈ $0.0000073, which rounds to about $0.00001 per 1,000.
- Throughput: one core handles about 1,500 predictions per second, so clinic volumes need essentially no extra hardware.

Fully loaded, the server's cost matters more than the compute. Assumed: about $80/month for hardware amortization, power, and maintenance.

- At 30,000 predictions/month (1,000/day): $80 / 30 = $2.67 per 1,000.
- At 300,000/month: about $0.27 per 1,000.
- At 1,000,000/month: about $0.08 per 1,000.

Break-even against GPT-4o is about 84,000 predictions/month (80 / 0.95 × 1,000). Below that volume, a server dedicated only to this model costs more per prediction than the API. If the server already runs other workloads, the marginal figure of about $0.00001 is the relevant one.

## (b) GPT-4o API

Assumed prices: $2.50 per 1M input tokens and $10.00 per 1M output tokens (standard synchronous GPT-4o pricing as I know it). Check the current price list, since these may have changed by December 2026.

Per 1,000 requests:
- Input: 1,000 × 300 = 300,000 tokens × $2.50 / 1M = $0.75
- Output: 1,000 × 20 = 20,000 tokens × $10.00 / 1M = $0.20
- Total: $0.95 per 1,000, or about $0.00095 per request.

Adjustments:
- Batch API (50% discount, if latency is not an issue): about $0.48 per 1,000.
- Prompt caching: OpenAI's automatic caching applies only to prompts of about 1,024 tokens or more, so a 300-token prompt would get no discount.
- Retries, rate-limit overhead, and engineering time are excluded.

## Assumptions

- The LightGBM figure covers inference only. Feature lookup, database access, and model loading are excluded, and they may cost more than the 0.66 ms of inference.
- The server cost of about $80/month is a placeholder. Replace it with the clinic's actual figure.
- Latency is not part of the cost comparison, but a local call takes under 1 ms, while a cloud LLM call typically takes hundreds of milliseconds to seconds.
- The API figures assume no caching, no batching, and no retries.
