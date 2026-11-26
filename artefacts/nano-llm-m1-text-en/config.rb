# Configuration for nano-llm-m1-text-en.
# vocab_size is assigned after the tokenizer builds the vocabulary.
NANO_LLM_MODEL_CONFIG = {
  model_name: "nano-llm-m1-text-en",
  architecture: {
    type: "decoder_only_transformer",
    vocab_size: nil,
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
