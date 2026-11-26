require "minitest/autorun"
require_relative "../lib/feed_forward"

class FeedForwardTest < Minitest::Test
  def setup
    @network = NanoLLM::FeedForward.new(
      input_dim: 16,
      hidden_dim: 64,
      output_dim: 16,
      seed: 42
    )
  end

  def test_output_shape_matches_sequence_and_output_dimensions
    output = @network.forward([[0.1] * 16, [0.2] * 16, [0.3] * 16])

    assert_equal 3, output.length
    assert output.all? { |vector| vector.length == 16 }
  end

  def test_single_vector_is_supported
    assert_equal 1, @network.forward([[0.1] * 16]).length
  end

  def test_initialization_is_deterministic_with_same_seed
    other = NanoLLM::FeedForward.new(input_dim: 16, hidden_dim: 64, seed: 42)

    assert_equal @network.weights_input, other.weights_input
    assert_equal @network.weights_output, other.weights_output
  end

  def test_different_seeds_produce_different_weights
    other = NanoLLM::FeedForward.new(input_dim: 16, hidden_dim: 64, seed: 7)

    refute_equal @network.weights_input, other.weights_input
  end

  def test_weight_and_bias_dimensions
    assert_equal [16, 64], [@network.weights_input.length, @network.weights_input.first.length]
    assert_equal 64, @network.bias_hidden.length
    assert_equal [64, 16], [@network.weights_output.length, @network.weights_output.first.length]
    assert_equal 16, @network.bias_output.length
  end

  def test_rejects_empty_input
    assert_raises(ArgumentError) { @network.forward([]) }
  end

  def test_rejects_wrong_vector_dimension
    assert_raises(ArgumentError) { @network.forward([[1.0, 2.0]]) }
  end

  def test_rejects_non_numeric_values
    assert_raises(ArgumentError) { @network.forward([["x"] + [0.0] * 15]) }
  end

  def test_rejects_invalid_dimensions
    assert_raises(ArgumentError) do
      NanoLLM::FeedForward.new(input_dim: 0, hidden_dim: 64)
    end
  end
end
