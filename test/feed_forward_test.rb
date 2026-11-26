require "minitest/autorun"
require_relative "../lib/feed_forward"

class FeedForwardTest < Minitest::Test
  def setup
    @network = NanoLLM::FeedForward.new(input_dim: 2, hidden_dim: 2, output_dim: 2, seed: 3)
  end

  def test_forward_shape
    result = @network.forward([[0.2, -0.1], [0.5, 0.3]])
    assert_equal 2, result.length
    assert_equal [2, 2], result.map(&:length)
  end

  def test_backward_shapes
    result = @network.backward([[0.2, -0.1], [0.5, 0.3]], [[1.0, -0.5], [0.25, 0.75]])
    assert_equal [2, 2], result[:input_gradient].map(&:length)
    assert_equal [2, 2], result[:weights_input_gradient].map(&:length)
    assert_equal 2, result[:bias_hidden_gradient].length
    assert_equal [2, 2], result[:weights_output_gradient].map(&:length)
    assert_equal 2, result[:bias_output_gradient].length
  end

  def test_backward_input_gradient_matches_finite_difference
    input = [[0.2, 0.7]]
    upstream = [[0.4, -0.2]]
    analytic = @network.backward(input, upstream)[:input_gradient][0][0]
    original = input[0][0]
    epsilon = 1e-5
    input[0][0] = original + epsilon
    plus = @network.forward(input)[0].zip(upstream[0]).sum { |a, b| a * b }
    input[0][0] = original - epsilon
    minus = @network.forward(input)[0].zip(upstream[0]).sum { |a, b| a * b }
    input[0][0] = original
    numeric = (plus - minus) / (2 * epsilon)
    assert_in_delta numeric, analytic, 1e-4
  end


  def test_rejects_invalid_output_gradient
    assert_raises(ArgumentError) { @network.backward([[1.0, 2.0]], [[1.0]]) }
  end
end
