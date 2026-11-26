# frozen_string_literal: true

# Initial configuration for nano-llm-m1-text-en.
# Values are educational starting points and may be revised as components are implemented.
NANO_LLM_M1_TEXT_EN_CONFIG = {
  model_name: "nano-llm-m1-text-en",

  architecture: {
    type: "decoder_only_transformer",
    modality: "text",
    language: "en",
    vocab_size: nil, # Determined when tokenizer vocabulary is built.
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
