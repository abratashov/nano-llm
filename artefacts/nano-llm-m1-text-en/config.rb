# Configuration for nano-m1.
#
# These values establish a small starting model for educational experiments.
# They will be consumed by the model implementation in later PRs.


NANO_M1_CONFIG = {
  model_name: "nano-llm-m1-text-en",

  architecture: {
    type: "decoder_only_transformer",
    vocab_size: nil,       # Determined after building the tokenizer.
    embedding_dim: 16,
    num_layers: 1,
    num_heads: 2,
    feed_forward_dim: 64,
    context_length: 32
  },

  training: {
    batch_size: 4,
    epochs: 100,
    learning_rate: 0.001,
    seed: 42
  }
}.freeze
