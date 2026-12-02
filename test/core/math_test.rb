# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/core/math'

class MathFunctionsTest < Minitest::Test
  include NanoLLM::MathFunctions

  def test_relu
    assert_equal 0.0, relu(-3)
    assert_equal 0.0, relu(0)
    assert_equal 5, relu(5)
  end

  def test_relu_derivative
    assert_equal 0.0, relu_derivative(-1)
    assert_equal 0.0, relu_derivative(0)
    assert_equal 1.0, relu_derivative(1)
  end

  def test_sigmoid
    assert_in_delta 0.5, sigmoid(0), 1e-12
    assert_operator sigmoid(-10), :>, 0
    assert_operator sigmoid(10), :<, 1
  end

  def test_sigmoid_is_stable_for_large_values
    assert_in_delta 1.0, sigmoid(1000), 1e-12
    assert_in_delta 0.0, sigmoid(-1000), 1e-12
  end

  def test_sigmoid_derivative
    assert_in_delta 0.25, sigmoid_derivative(0), 1e-12
  end

  def test_tanh
    assert_in_delta 0.0, tanh(0), 1e-12
    assert_in_delta 1.0, tanh(100), 1e-12
    assert_in_delta(-1.0, tanh(-100), 1e-12)
  end

  def test_tanh_derivative
    assert_in_delta 1.0, tanh_derivative(0), 1e-12
  end

  def test_softmax_probabilities_sum_to_one
    probabilities = softmax([1.0, 2.0, 3.0])
    assert_in_delta 1.0, probabilities.sum, 1e-12
    assert(probabilities.all? { |probability| probability.between?(0.0, 1.0) })
  end

  def test_softmax_preserves_order
    probabilities = softmax([1.0, 2.0, 3.0])
    assert_operator probabilities[0], :<, probabilities[1]
    assert_operator probabilities[1], :<, probabilities[2]
  end

  def test_softmax_is_stable_for_large_logits
    probabilities = softmax([1000.0, 1001.0, 1002.0])
    assert probabilities.all?(&:finite?)
    assert_in_delta 1.0, probabilities.sum, 1e-12
  end

  def test_softmax_temperature_changes_distribution_sharpness
    regular = softmax([1.0, 2.0, 3.0])
    sharper = softmax([1.0, 2.0, 3.0], temperature: 0.5)

    assert_operator sharper.last, :>, regular.last
    assert_in_delta 1.0, sharper.sum, 1e-12
  end

  def test_softmax_rejects_invalid_temperature
    assert_raises(ArgumentError) { softmax([1.0, 2.0], temperature: 0.0) }
  end

  def test_softmax_rejects_empty_vector
    assert_raises(ArgumentError) { softmax([]) }
  end

  def test_cross_entropy_with_class_index
    assert_in_delta(-Math.log(0.8), cross_entropy([0.1, 0.8, 0.1], 1), 1e-12)
  end

  def test_cross_entropy_with_target_distribution
    actual = cross_entropy([0.25, 0.75], [0.0, 1.0])
    assert_in_delta(-Math.log(0.75), actual, 1e-12)
  end

  def test_cross_entropy_clamps_zero_probability
    assert cross_entropy([0.0, 1.0], 0).finite?
  end

  def test_cross_entropy_rejects_invalid_target_index
    assert_raises(ArgumentError) { cross_entropy([0.2, 0.8], 2) }
  end
end
