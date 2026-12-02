# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/nn/positional_encoding'

class PositionalEncodingTest < Minitest::Test
  def setup
    @encoding = NanoLLM::PositionalEncoding.new(embedding_dim: 4, max_length: 8)
  end

  def test_position_zero
    vector = @encoding.at(0)
    assert_equal 4, vector.length
    assert_in_delta 0.0, vector[0], 1e-12
    assert_in_delta 1.0, vector[1], 1e-12
    assert_in_delta 0.0, vector[2], 1e-12
    assert_in_delta 1.0, vector[3], 1e-12
  end

  def test_positions_differ
    refute_equal @encoding.at(1), @encoding.at(2)
  end

  def test_forward_shape
    result = @encoding.forward(3)
    assert_equal 3, result.length
    assert(result.all? { |row| row.length == 4 })
  end

  def test_forward_values_match_at
    assert_equal @encoding.at(2), @encoding.forward(3)[2]
  end

  def test_rejects_zero_sequence_length
    assert_raises(ArgumentError) { @encoding.forward(0) }
  end

  def test_rejects_length_over_limit
    assert_raises(ArgumentError) { @encoding.forward(9) }
  end

  def test_rejects_invalid_position
    assert_raises(ArgumentError) { @encoding.at(-1) }
    assert_raises(ArgumentError) { @encoding.at(8) }
  end

  def test_rejects_invalid_dimensions
    assert_raises(ArgumentError) { NanoLLM::PositionalEncoding.new(embedding_dim: 0, max_length: 8) }
    assert_raises(ArgumentError) { NanoLLM::PositionalEncoding.new(embedding_dim: 4, max_length: 0) }
  end
end
