require "minitest/autorun"
require_relative "../lib/self_attention"

class SelfAttentionTest < Minitest::Test
  def input
    [[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, 0.5, 0.2], [0.3, 0.1, 1.0, 0.0]]
  end

  def test_output_shape_matches_input
    result = NanoLLM::SelfAttention.new(embedding_dim: 4).forward(input)
    assert_equal 3, result.length
    assert result.all? { |row| row.length == 4 }
  end

  def test_reproducible_initialization
    a = NanoLLM::SelfAttention.new(embedding_dim: 4, seed: 12)
    b = NanoLLM::SelfAttention.new(embedding_dim: 4, seed: 12)
    assert_equal a.weights, b.weights
  end

  def test_different_seeds_produce_different_weights
    a = NanoLLM::SelfAttention.new(embedding_dim: 4, seed: 1)
    b = NanoLLM::SelfAttention.new(embedding_dim: 4, seed: 2)
    refute_equal a.weights, b.weights
  end

  def test_causal_attention_does_not_depend_on_future_tokens
    layer = NanoLLM::SelfAttention.new(embedding_dim: 4, seed: 42)
    first = layer.forward(input)
    changed = input.dup
    changed[2] = [100.0, -100.0, 30.0, 5.0]
    second = layer.forward(changed)
    assert_equal first[0], second[0]
    assert_equal first[1], second[1]
  end

  def test_invalid_dimensions
    [0, 2.5, -1, "4", nil, []].each do |value|
      assert_raises(ArgumentError) { NanoLLM::SelfAttention.new(embedding_dim: value) }
    end
  end

  def test_invalid_inputs
    layer = NanoLLM::SelfAttention.new(embedding_dim: 4)
    [[], [[1, 2]], [[1, 2, 3, "x"]], nil].each do |value|
      assert_raises(ArgumentError) { layer.forward(value) }
    end
  end
end
