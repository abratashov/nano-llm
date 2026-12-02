# frozen_string_literal: true

require 'minitest/autorun'
require 'tempfile'
require 'yaml'
require_relative '../../lib/cli/build_model'

class BuildModelTest < Minitest::Test
  def test_loads_yaml_model_config
    Tempfile.create(['model-config', '.yml']) do |file|
      write_model_config(file)
      assert_model_config(NanoLLM::BuildModel.load_config(file.path))
    end
  end

  def write_model_config(file)
    file.write({
      'model' => { 'type' => 'decoder_only_transformer' },
      'architecture' => { 'embedding_dim' => 8, 'num_layers' => 1, 'num_heads' => 2,
                          'feed_forward_dim' => 16, 'context_length' => 64 },
      'training' => { 'epochs' => 40, 'learning_rate' => 0.01, 'seed' => 42 }
    }.to_yaml)
    file.flush
  end

  def assert_model_config(config)
    assert_equal 8, config[:architecture][:embedding_dim]
    assert_equal 1, config[:architecture][:num_layers]
    assert_equal 40, config[:training][:epochs]
    assert_equal 42, config[:training][:seed]
  end
end
