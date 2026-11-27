require_relative "embedding"
require_relative "positional_encoding"
require_relative "multi_head_attention"
require_relative "feed_forward"
require_relative "transformer_block"
require_relative "decoder_only_transformer"

module NanoLLM
  class ModelFactory
    def self.build(tokenizer:, config:)
      model_config = symbolize_keys(config)
      model_type = model_config.fetch(:model).fetch(:type)
      raise ArgumentError, "unsupported model type: #{model_type}" unless model_type == "decoder_only_transformer"

      architecture = model_config.fetch(:architecture)
      training = model_config.fetch(:training)
      dim = architecture.fetch(:embedding_dim)
      seed = training.fetch(:seed)
      blocks = Array.new(architecture.fetch(:num_layers)) do |index|
        block_seed = seed + (index * 2) + 1
        attention = MultiHeadAttention.new(
          embedding_dim: dim,
          num_heads: architecture.fetch(:num_heads),
          seed: block_seed
        )
        feed_forward = FeedForward.new(
          input_dim: dim,
          hidden_dim: architecture.fetch(:feed_forward_dim),
          seed: block_seed + 1
        )
        TransformerBlock.new(embedding_dim: dim, attention: attention, feed_forward: feed_forward)
      end

      DecoderOnlyTransformer.new(
        vocab_size: tokenizer.vocabulary.length,
        embedding_dim: dim,
        embedding: Embedding.new(vocab_size: tokenizer.vocabulary.length, embedding_dim: dim, seed: seed),
        positional_encoding: PositionalEncoding.new(embedding_dim: dim, max_length: architecture.fetch(:context_length)),
        blocks: blocks,
        seed: seed + (architecture.fetch(:num_layers) * 2) + 1
      )
    end

    def self.symbolize_keys(value)
      case value
      when Hash
        value.each_with_object({}) { |(key, item), result| result[key.to_sym] = symbolize_keys(item) }
      when Array
        value.map { |item| symbolize_keys(item) }
      else
        value
      end
    end
  end
end
