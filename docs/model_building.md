# Model building

Run `bin/build MODEL_NAME` to train a model from its source files under
`artefacts/MODEL_NAME/`. The build reads `config.yml` and the train, validation,
and test datasets under `data/`.

## Build flow

```mermaid
flowchart TD
    command["bin/build MODEL_NAME"] --> build["BuildModel.run"]
    inputs["config.yml + data/train.yml, validation.yml, test.yml"] --> build
    build --> experiment["Experiment.new(config)"]
    experiment --> run["Experiment.run(...)"]
    run --> runner["ExperimentRunner.run(...)"]

    subgraph pipeline["Experiment pipeline"]
        runner --> prepare["Load datasets, build tokenizer from training data, encode splits"]
        prepare --> factory["ModelFactory builds the decoder-only Transformer"]
        factory --> train["Trainer fits the model with configured optimizer and scheduler"]
        train --> assess["Evaluate results and generate >sample responses"]
    end

    assess --> persist["BuildModel saves artifacts"]
    persist --> outputs["tokenizer.json, checkpoint.json, config.json, results.json"]
```

The tokenizer is built from the training data; validation and test data are
encoded for evaluation. The model weights are trained on the training data,
with validation data used during training for monitoring.

## Where the steps live

- [`bin/build`](../bin/build) — command-line entry point; passes `MODEL_NAME` to
  the build implementation.
- [`lib/cli/build_model.rb`](../lib/cli/build_model.rb) — validates source files,
  starts the experiment, and writes the build artifacts.
- [`lib/experiments/experiment.rb`](../lib/experiments/experiment.rb) and
  [`lib/experiments/experiment_runner.rb`](../lib/experiments/experiment_runner.rb)
  — coordinate configuration and the training/evaluation pipeline.
- [`lib/data/`](../lib/data/) — dataset loading, tokenization, and conversation
  encoding.
- [`lib/core/vector.rb`](../lib/core/vector.rb) — canonical vector operations
  used by matrices, attention, and model components.
- [`lib/core/math.rb`](../lib/core/math.rb) — shared activation, probability,
  softmax, and cross-entropy helpers.
- [`lib/nn/`](../lib/nn/) — model factory and neural-network components.
- [`lib/training/`](../lib/training/) — loss, trainer, optimizers, and learning
  rate scheduling.
- [`lib/evaluation/evaluation.rb`](../lib/evaluation/evaluation.rb) and
  [`lib/runtime/text_generator.rb`](../lib/runtime/text_generator.rb) — evaluation
  and sample generation.
- [`lib/runtime/checkpoint.rb`](../lib/runtime/checkpoint.rb) — checkpoint
  persistence.
