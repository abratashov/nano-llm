require "minitest/autorun"
require "tempfile"
require_relative "../lib/configuration"


class ConfigurationTest < Minitest::Test
  def valid_config
    {
      model_name: "nano-llm-m1-text-en",
      architecture: { type: "decoder_only_transformer", vocab_size: nil, embedding_dim: 16, num_layers: 1, num_heads: 2, feed_forward_dim: 64, context_length: 32 },
      training: { batch_size: 4, epochs: 100, learning_rate: 0.001, seed: 42 }
    }
  end


  def test_loads_valid_configuration
    config = NanoLLM::Configuration.new(**valid_config)
    assert_equal "nano-llm-m1-text-en", config.model_name
    assert_equal 16, config.architecture[:embedding_dim]
    assert_equal 0.001, config.training[:learning_rate]
  end

  def test_accesses_sections
    config = NanoLLM::Configuration.new(**valid_config)
    assert_equal config.architecture, config[:architecture]
    assert_equal config.training, config[:training]
  end

  def test_rejects_unknown_section
    config = NanoLLM::Configuration.new(**valid_config)
    assert_raises(KeyError) { config[:data] }
  end

  def test_rejects_embedding_dimension_not_divisible_by_heads
    values = valid_config
    values[:architecture][:embedding_dim] = 15
    assert_raises(ArgumentError) { NanoLLM::Configuration.new(**values) }
  end

  def test_rejects_non_positive_architecture_values
    values = valid_config
    values[:architecture][:num_layers] = 0
    assert_raises(ArgumentError) { NanoLLM::Configuration.new(**values) }
  end

  def test_rejects_non_positive_training_values
    values = valid_config
    values[:training][:epochs] = 0
    assert_raises(ArgumentError) { NanoLLM::Configuration.new(**values) }
  end

  def test_rejects_invalid_learning_rate
    values = valid_config
    values[:training][:learning_rate] = 0
    assert_raises(ArgumentError) { NanoLLM::Configuration.new(**values) }
  end

  def test_config_loader
    path = File.expand_path("../artefacts/nano-llm-m1-text-en/config.rb", __dir__)
    config = NanoLLM::Configuration.load(path)
    assert_equal "nano-llm-m1-text-en", config.model_name
    assert_nil config.architecture[:vocab_size]
  end
end
