# TinyStories language-model experiments

This package is intentionally separate from `learning_dynamics.transformers`, whose
models and diagnostics are specialized for the synthetic HMM experiments.

The baseline architecture has one physical causal Transformer block, a
4,096-token byte-level BPE vocabulary, context length 256, width 256, four
attention heads, and a 1,024-unit GELU MLP. Input and output embeddings are
tied. At `n_loops: 1` it has exactly 1,904,384 trainable parameters.

The execution order is:

1. Prepare the canonical corpus once with `learning_dynamics.language.prepare`.
2. Run the smoke sweep.
3. Run `tinystories_k1_lr_pilot.yaml` on four GPUs.
4. Use `learning_dynamics.language.select_lr` to record the predetermined selection
   and emit a four-seed full-run sweep.
5. Run the emitted sweep through `learning_dynamics.language.sweep`.

All training is controlled by target-token counts rather than nominal epochs.
The data loader shuffles deterministic indices into a single memory-mapped
token stream, so pilots with a common seed see identical batches.
