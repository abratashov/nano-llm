# nano-llm

A minimal LLM framework implemented from scratch in pure Ruby. The project explores tokenization, embeddings, positional information, self-attention, Transformer blocks, training, and inference.

## Principles

- Pure Ruby, using the standard library only.
- Learn by implementing and inspecting the math directly.
- Develop incrementally in small, testable PRs.
- Keep shared framework code separate from model-specific configuration, data, and generated artifacts.


## Structure

```text
nano-llm/
├── lib/                    # Reusable framework code
├── bin/                    # CLI entry points (planned)
├── test/                   # Tests
└── artefacts/
    └── nano-llm-m1-text-en/
        ├── config.rb
        ├── data/            # Source datasets
        ├── build/           # Generated build products
        ├── weights/         # Final model parameters
        └── checkpoints/     # Intermediate training states
```

## Planned commands

These commands are planned; they are not implemented yet.

```bash
# Source models live under `artefacts/<model-name>/`, generated artifacts are kept out of Git under the same folder
# Build model:
bin/build nano-llm-m1-text-en

# Run an existing model without training:
bin/run nano-llm-m1-text-en
bin/chat nano-llm-m1-text-en # alias
# Chat commands: `/reset`, `/exit`, `/quit`, or Ctrl+D.

# Experiment smoke test: `bin/run_experiment`
bin/run_experiment

# Benchmark a built model against a dataset without retraining:
bin/benchmark nano-llm-m1-text-en artefacts/nano-llm-m1-text-en/data/test.yml
```

## Development

Run tests with Ruby's bundled Minitest (no additional gem installation needed):

```bash
bin/test
```

## Model settings

**Optimizers and learning-rate schedules**

Training supports optimizers:
- `sgd` (default).
- `adam` include `beta1`, `beta2`, and `epsilon`.
- `adamw` additionally supports `weight_decay`.

Learning-rate scheduling supports `constant` (default), `exponential`, and `cosine`, configured under `training.scheduler`. For example:

```yaml
training:
  optimizer:
    type: adamw
    weight_decay: 0.01
  scheduler:
    type: cosine
    minimum_rate: 0.0001
```

Training history records learning rate, optimizer steps, gradient norms, and clipping counts per epoch.


## Roadmap

1. Initialize project structure and documentation.
2. Vector and matrix operations.
3. Mathematical functions and numerical checks.
4. Model configuration.
5. Versioned BPE tokenizer.
6. Dataset preparation.
7. Token embeddings.
8. Positional encoding.
9. Self-attention.
10. Multi-head attention.
11. Feed-forward network.
12. Transformer block.
13. Complete decoder-only Transformer.
14. Forward pass and language-model loss.
15. Backpropagation.
16. Optimizer.
17. Training loop.
18. Checkpoints and model persistence.
19. Text generation.
20. Interactive chat CLI.
21. Build CLI.
22. Evaluation.
23. Training and inference improvements.
24. Additional model support.
