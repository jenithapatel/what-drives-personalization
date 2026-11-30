# Examples

Three LongLaMP test instances, one per task, generated with Grok-4.1-Fast. Each file shows the task input, the user's reference text, the four retrieved samples, every method's output, the per-instance judge scores, and the full StylePrism profile.

| Task | Instance | Style Fidelity (LongLaMP / SP-Infer / SP-Refine) | File |
|---|---|---|---|
| Abstract generation | `idx_4462` | 2.8 / 4.0 / 4.0 | [abstract_idx_4462.md](abstract_idx_4462.md) |
| Review writing | `idx_574` | 2.4 / 2.6 / 3.6 | [review_idx_574.md](review_idx_574.md) |
| Topic writing (Reddit) | `idx_765` | 1.4 / 2.6 / 2.6 | [topic_idx_765.md](topic_idx_765.md) |

`examples.json` holds the same content in machine-readable form.

These instances were selected as clear illustrations of the method (a valid profile and a visible style gain over LongLaMP); they are not a random sample. Aggregate results over the full test sets are in the top-level README.

Texts come from the public LongLaMP benchmark (Kumar et al., 2024) and are reproduced only to illustrate the method.
