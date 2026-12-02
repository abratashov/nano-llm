# frozen_string_literal: true

require_relative 'embedding'
require_relative 'positional_encoding'
require_relative 'multi_head_attention'
require_relative 'feed_forward'
require_relative 'transformer_block'
require_relative 'decoder_only_transformer'

module NanoLLM
  class ModelFactory
    def self.build(tokenizer:, config:)
      model_config = symbolize_keys(config)
      validate_model_type!(model_config.fetch(:model).fetch(:type))
      architecture = model_config.fetch(:architecture)
      seed = model_config.fetch(:training).fetch(:seed)
      build_decoder(tokenizer, architecture, seed)
    end

    def self.validate_model_type!(model_type)
      return if model_type == 'decoder_only_transformer'

      raise ArgumentError, "unsupported model type: #{model_type}"
    end
    private_class_method :validate_model_type!

    def self.build_decoder(tokenizer, architecture, seed)
      dimension = architecture.fetch(:embedding_dim)
      blocks = Array.new(architecture.fetch(:num_layers)) do |index|
        build_block(architecture, dimension, seed, index)
      end
      DecoderOnlyTransformer.new(**decoder_options(tokenizer, architecture, dimension, seed, blocks))
    end
    private_class_method :build_decoder

    def self.decoder_options(tokenizer, architecture, dimension, seed, blocks)
      embedding_options(tokenizer, dimension, seed).merge(
        transformer_options(architecture, dimension, seed, blocks)
      )
    end
    private_class_method :decoder_options

    def self.embedding_options(tokenizer, dimension, seed)
      {
        vocab_size: tokenizer.vocabulary.length,
        embedding_dim: dimension,
        embedding: Embedding.new(vocab_size: tokenizer.vocabulary.length, embedding_dim: dimension, seed: seed)
      }
    end
    private_class_method :embedding_options

    def self.transformer_options(architecture, dimension, seed, blocks)
      position_encoding = PositionalEncoding.new(
        embedding_dim: dimension,
        max_length: architecture.fetch(:context_length)
      )
      {
        positional_encoding: position_encoding,
        blocks: blocks,
        seed: seed + (architecture.fetch(:num_layers) * 2) + 1
      }
    end
    private_class_method :transformer_options

    def self.build_block(architecture, dimension, seed, index)
      block_seed = seed + (index * 2) + 1
      attention = build_attention(architecture, dimension, block_seed)
      feed_forward = build_feed_forward(architecture, dimension, block_seed)
      TransformerBlock.new(embedding_dim: dimension, attention: attention, feed_forward: feed_forward)
    end
    private_class_method :build_block

    def self.build_attention(architecture, dimension, seed)
      MultiHeadAttention.new(embedding_dim: dimension, num_heads: architecture.fetch(:num_heads), seed: seed)
    end
    private_class_method :build_attention

    def self.build_feed_forward(architecture, dimension, seed)
      FeedForward.new(input_dim: dimension, hidden_dim: architecture.fetch(:feed_forward_dim), seed: seed + 1)
    end
    private_class_method :build_feed_forward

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
