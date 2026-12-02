# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/nn/linear'

class LinearTest < Minitest::Test
  def layer
    NanoLLM::Linear.new(input_dim: 2, output_dim: 2,
                        weights: [[1.0, 2.0], [3.0, 4.0]], bias: [0.5, -0.5])
  end

  def test_forward_vector
    assert_equal [7.5, 9.5], layer.forward([1.0, 2.0])
  end

  def test_forward_sequence
    assert_equal [[7.5, 9.5], [4.5, 5.5]], layer.forward([[1.0, 2.0], [1.0, 1.0]])
  end

  def test_backward_vector_gradients
    result = layer.backward([2.0, 3.0], [0.5, -1.0])
    assert_equal [-1.5, -2.5], result[:input_gradient]
    assert_equal [[1.0, -2.0], [1.5, -3.0]], result[:weight_gradient]
    assert_equal [0.5, -1.0], result[:bias_gradient]
  end

  def test_backward_sequence_accumulates_parameter_gradients
    result = layer.backward([[1.0, 2.0], [3.0, 4.0]], [[1.0, 0.0], [0.0, 2.0]])
    assert_equal [[1.0, 6.0], [2.0, 8.0]], result[:weight_gradient]
    assert_equal [1.0, 2.0], result[:bias_gradient]
    assert_equal [[1.0, 3.0], [4.0, 8.0]], result[:input_gradient]
  end

  def test_rejects_invalid_input
    assert_raises(ArgumentError) { layer.forward([1.0]) }
    assert_raises(ArgumentError) { layer.forward([1.0, 'x']) }
  end

  def test_rejects_invalid_gradient_shape
    assert_raises(ArgumentError) { layer.backward([1.0, 2.0], [1.0]) }
    assert_raises(ArgumentError) { layer.backward([[1.0, 2.0]], [[1.0, 1.0], [2.0, 2.0]]) }
  end
end
