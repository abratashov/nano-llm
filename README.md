# nano-llm

A minimal LLM framework implemented from scratch in pure Ruby.

The project explores the internal mechanics of language models step by step: tokenization, embeddings, positional information, self-attention, Transformer blocks, training, and inference.

## Principles

- **Pure Ruby:** no external gems, ML libraries, or machine-learning frameworks.
- **Learn by implementation:** numerical operations and model components are built explicitly so their behavior can be inspected.
- **Incremental development:** each component is introduced in a small, testable PR.
- **Reusable framework:** model-specific configuration, data, and generated artifacts live separately from shared framework code.

## Project structure

```text
nano-llm/
├── lib/                    # Reusable framework implementation
├── bin/                    # Command-line entry points
├── test/                   # Tests
├── artefacts/
│   └── nano-llm-m1-text-en/
│       ├── config.rb        # Configuration for the first model
│       ├── data/            # Source training, validation, and test data
│       ├── build/           # Generated tokenizer and build metadata
│       ├── weights/         # Final trained model parameters
│       └── checkpoints/     # Intermediate training states
├── .gitignore
└── README.md
```

## Planned commands

These commands describe the intended interface; they are not implemented yet.


```bash
bin/build nano-llm-m1-text-en
bin/run nano-llm-m1-text-en
```

- `bin/build <model-name>` will prepare data, train the selected model, and save its weights and build metadata.
- `bin/run <model-name>` will load the saved model and start interactive inference without retraining it.

## Model artifacts

Each model has its own directory under `artefacts/`.

- `data/` contains source datasets maintained as project inputs.
- `build/` contains generated build products, such as the finalized tokenizer, a snapshot of training settings, and metrics.
- `weights/` contains the final trained parameters used for inference.
- `checkpoints/` contains intermediate training states used to resume training.

Generated files are kept separate from source data. The `.gitignore` excludes generated model state by default; source datasets and model configuration remain ordinary project files.


## Development roadmap

1. Project structure and documentation.
2. Vector and matrix operations.
3. Mathematical functions and numerical checks.
4. Model configuration.
5. Tokenizer.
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
24. Support for additional models.

## Requirements

- Ruby (the implementation will use the Ruby standard library only).
