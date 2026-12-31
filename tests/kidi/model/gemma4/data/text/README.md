# Gemma 4 Numerical Fixture

This is a randomly initialized four-layer text model, not pretrained model data.
It exercises grouped-query attention, sliding-window masking, global partial
RoPE, shared K/V, double-width MLPs, per-layer embeddings, and logit softcapping.
The C++ test compares full-prefix and incremental logits on CPU and Metal with
independently computed Transformers FP32 outputs.

Generated using PyTorch 2.14.0 and Transformers 5.17.0, seed 173:

```sh
python tests/kidi/model/gemma4/reference.py tests/kidi/model/gemma4/data/text
```

Normal CTest execution reads the checked-in fixtures and does not require Python,
PyTorch, Transformers, a network connection, or a pretrained checkpoint.

The extension's CPU Wasm test also creates an in-memory variant: it zeros the
matrix projections and sets three token embeddings to produce a fixed word
followed by EOS. This tests multi-section summary/translation sequencing, token
budgets, rolling summary replacement, and cancellation through actual inference
without relying on random stopping behavior. It does not change this checkpoint
or measure writing quality.