# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/data/tokenizer'
require_relative '../../lib/nn/model_factory'

class ModelFactoryTest < Minitest::Test
  def test_builds_configured_number_of_transformer_layers
    tokenizer = NanoLLM::Tokenizer.new.build(['hello world'])
    model = NanoLLM::ModelFactory.build(tokenizer: tokenizer, config: model_config)
    assert_equal 2, model.blocks.length
  end

  def model_config
    {
      model: { type: 'decoder_only_transformer' },
      architecture: {
        embedding_dim: 8, num_layers: 2, num_heads: 2,
        feed_forward_dim: 16, context_length: 32
      },
      training: { epochs: 1, learning_rate: 0.01, seed: 42 }
    }
  end

  def test_requires_explicit_configuration
    tokenizer = NanoLLM::Tokenizer.new.build(['hello world'])
    assert_raises(KeyError) { NanoLLM::ModelFactory.build(tokenizer: tokenizer, config: {}) }
  end
end
