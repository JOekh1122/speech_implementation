# 0003: Confidence-Gated Dialect Routing

Status: accepted

Our Dialect Router will require both `top1_prob >= τ` (default `0.65`, tuned on the validation split) and a covered specialist `DialectCode` (`MSA`, `EGY`, `MOR`, `GLF`) before dispatching an Utterance to a Specialist Adapter; otherwise, it dispatches to the Pooled Adapter. Users can also manually override routing in the UI (`Auto`, `MSA`, `EGY`, `MOR`, `GLF`, or `Other`).

## Considered Options

- **Unconditional ArgMax routing (original VoxArabica)**: Rejected because borderline DID predictions (e.g., 42% `MOR` vs. 39% `EGY`) cause Dialect Clash, actively corrupting lexical output worse than a dialect-pooled model.

## Consequences

- Uncertain, noisy, or uncovered-dialect Utterances gracefully degrade to the Pooled Adapter instead of suffering Dialect Clash.
- Validation experiments must sweep `τ` to verify the accuracy-vs-coverage trade-off between Specialist and Pooled routing.
