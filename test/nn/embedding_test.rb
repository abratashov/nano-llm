# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/nn/embedding'

class EmbeddingTest < Minitest::Test
  def setup
    @embedding = NanoLLM::Embedding.new(vocab_size: 5, embedding_dim: 3, seed: 7)
  end

  def test_matrix_dimensions
    assert_equal 5, @embedding.weights.length
    assert(@embedding.weights.all? { |row| row.length == 3 })
  end

  def test_lookup_returns_vector_for_token_id
    vector = @embedding.lookup(2)
    assert_equal 3, vector.length
    assert_equal @embedding.weights[2], vector
  end

  def test_forward_maps_sequence_to_vectors
    result = @embedding.forward([1, 3])
    assert_equal [@embedding.lookup(1), @embedding.lookup(3)], result
  end

  def test_seed_produces_repeatable_initialization
    other = NanoLLM::Embedding.new(vocab_size: 5, embedding_dim: 3, seed: 7)
    assert_equal @embedding.weights, other.weights
  end

  def test_different_seed_changes_initialization
    other = NanoLLM::Embedding.new(vocab_size: 5, embedding_dim: 3, seed: 8)
    refute_equal @embedding.weights, other.weights
  end

  def test_rejects_invalid_dimensions
    assert_raises(ArgumentError) { NanoLLM::Embedding.new(vocab_size: 0, embedding_dim: 3) }
    assert_raises(ArgumentError) { NanoLLM::Embedding.new(vocab_size: 5, embedding_dim: -1) }
  end

  def test_rejects_out_of_range_token_id
    assert_raises(ArgumentError) { @embedding.lookup(-1) }
    assert_raises(ArgumentError) { @embedding.lookup(5) }
    assert_raises(ArgumentError) { @embedding.lookup('1') }
  end

  def test_rejects_invalid_forward_input
    assert_raises(ArgumentError) { @embedding.forward(1) }
    assert_raises(ArgumentError) { @embedding.forward([1, '2']) }
  end
end
