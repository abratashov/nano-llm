# nano-llm

## Content

- [Principles](#principles)
- [Commands](#commands)
- [Development](#development)
- [Model building](#model-building)
- [Model settings](#model-settings)
- [Example](#example)
- [Neural Networks Workshop](#neural-networks-workshop)
- [Roadmap](#roadmap)

A minimal LLM framework implemented from scratch in pure Ruby. The project explores the fundamentals of language models by implementing tokenization, embeddings, positional information, self-attention, Transformer blocks, training, and inference.

## Principles

- **Pure Ruby:** use the Ruby standard library only, without external dependencies.
- **Learn by implementation:** explore the underlying mathematics by implementing and inspecting it directly.
- **Incremental development:** build the framework through small, testable PRs.
- **Separation of concerns:** keep shared framework code separate from model-specific configuration, datasets, and generated artifacts.

## Commands

```bash
# Model source files live under artefacts/<model-name>/
# Generated artifacts are stored under the same directory
# and excluded from Git.

# Build a model (including training):
bin/build nano-llm-plato

# Run an existing model without retraining:
bin/run nano-llm-plato

# Start an interactive chat session (alias for bin/run):
bin/chat nano-llm-plato

# Start each message with a fresh context:
bin/chat --reset nano-llm-plato

# Generate a response of exactly 3 tokens:
bin/chat --res-size 3 nano-llm-plato

# Available chat commands: /reset, /exit, /quit, or Ctrl+D.

# Retrieve a stored answer without running the LLM.
# Multi-word queries are matched using the Dice similarity coefficient:
bin/chat --no-llm nano-llm-plato

# Run an experiment smoke test:
bin/run_experiment

# Benchmark a built model against a dataset without retraining:
bin/benchmark nano-llm-plato artefacts/nano-llm-plato/data/test.yml

# Export train, test, and validation exchanges as "id | user | assistant" rows:
bin/data_export nano-llm-plato

# Import train, test, and validation rows into dataset YAML files:
bin/data_import nano-llm-plato
```

## Development

```bash
# Install the test dependencies and run the Minitest suite.
bundle install

# The test runner enforces a minimum of 95% line coverage.
bin/test
```

## Model building

See the [model-building flow and code map](docs/model_building.md) for how a
model is trained and where each step lives.

## Model settings

### Tokenizer

The default `word` tokenizer treats each whole word as a single token.

To use subword tokenization, set `tokenizer.type` to `bpe`:

```yaml
tokenizer:
  type: bpe
```

### Optimizers and learning-rate schedules

Training supports the following optimizers:

- `sgd` (default).
- `adam`, with configurable `beta1`, `beta2`, and `epsilon`.
- `adamw`, which additionally supports `weight_decay`.

Learning-rate scheduling supports three strategies, configured under `training.scheduler`:

- `constant` (default).
- `exponential`.
- `cosine`.

Example configuration:

```yaml
training:
  optimizer:
    type: adamw
    weight_decay: 0.01
  scheduler:
    type: cosine
    minimum_rate: 0.0001
```

Training history records the learning rate, optimizer steps, gradient norms, and gradient clipping counts for each epoch.

## Example

See [nano-llm-lang](docs/nano_llm_lang.md) for an example of the framework running a tiny language model.

## Neural Networks Workshop

The [Neural Networks Workshop](docs/neural_networks_workshop.md) explains neural
network fundamentals and walks through a from-scratch XOR example. The
[Neural Network Cheat Sheet](docs/neural_network_cheat_sheet.md) summarizes the
terms, equations, and training process.

## Roadmap

1. Initialize project structure and documentation.
2. Vector and matrix operations.
3. Mathematical functions and numerical checks.
4. Model configuration.
5. Configurable word and versioned BPE tokenizers.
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
