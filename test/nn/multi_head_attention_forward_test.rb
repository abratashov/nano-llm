# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/nn/multi_head_attention'

class MultiHeadAttentionTest < Minitest::Test
  def setup
    @attention = NanoLLM::MultiHeadAttention.new(embedding_dim: 16, num_heads: 2, seed: 42)
    @inputs = Array.new(4) { |i| Array.new(16) { |j| (i + j + 1) / 10.0 } }
  end

  def test_head_dimensions
    assert_equal 2, @attention.num_heads
    assert_equal 8, @attention.head_dim
  end

  def test_forward_preserves_sequence_and_embedding_dimensions
    output = @attention.forward(@inputs)
    assert_equal 4, output.length
    assert(output.all? { |row| row.length == 16 })
  end

  def test_each_head_has_query_key_and_value_weights
    assert_equal 2, @attention.weights[:heads].length
    assert_head_weights(@attention.weights[:heads].first)
  end

  def assert_head_weights(head)
    assert_equal %i[q k v], head.keys
    assert_equal [16, 8], [head[:q].length, head[:q].first.length]
  end

  def test_output_projection_shape
    assert_equal [16, 16], [@attention.weights[:output].length, @attention.weights[:output].first.length]
  end

  def test_initialization_is_reproducible
    other = NanoLLM::MultiHeadAttention.new(embedding_dim: 16, num_heads: 2, seed: 42)
    assert_equal @attention.weights, other.weights
  end

  def test_different_seeds_produce_different_weights
    other = NanoLLM::MultiHeadAttention.new(embedding_dim: 16, num_heads: 2, seed: 7)
    refute_equal @attention.weights, other.weights
  end

  def test_rejects_non_divisible_dimensions
    assert_raises(ArgumentError) do
      NanoLLM::MultiHeadAttention.new(embedding_dim: 15, num_heads: 2)
    end
  end

  def test_rejects_invalid_head_count
    assert_raises(ArgumentError) do
      NanoLLM::MultiHeadAttention.new(embedding_dim: 16, num_heads: 0)
    end
  end

  def test_rejects_invalid_input_shape
    assert_raises(ArgumentError) { @attention.forward([[1.0, 2.0]]) }
  end
end
