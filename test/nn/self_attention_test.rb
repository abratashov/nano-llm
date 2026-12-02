# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/nn/self_attention'

class SelfAttentionBackpropTest < Minitest::Test
  def setup
    @layer = NanoLLM::SelfAttention.new(embedding_dim: 3, seed: 7)
    @inputs = [[0.2, -0.1, 0.4], [0.3, 0.5, -0.2]]
    @upstream = [[0.1, -0.3, 0.2], [-0.2, 0.4, 0.3]]
  end

  def loss(inputs)
    output = @layer.forward(inputs)
    output.each_index.sum { |i| output[i].each_index.sum { |j| output[i][j] * @upstream[i][j] } }
  end

  def test_backward_shapes
    @layer.forward(@inputs)
    result = @layer.backward(@inputs, @upstream)
    assert_gradient_shapes(result)
  end

  def assert_gradient_shapes(result)
    assert_equal [2, 3], [result[:input_gradient].length, result[:input_gradient].first.length]
    assert_equal %i[q k v o], result[:weight_gradients].keys
    result[:weight_gradients].each_value { |matrix| assert_equal [3, 3], [matrix.length, matrix.first.length] }
  end

  def test_input_gradient_matches_finite_difference
    @layer.forward(@inputs)
    analytical = @layer.backward(@inputs, @upstream)[:input_gradient]
    numerical = numerical_input_gradients
    assert_input_gradients(analytical, numerical)
  end

  def numerical_input_gradients
    @inputs.each_index.map do |i|
      @inputs[i].each_index.map { |j| numerical_input_gradient(i, j) }
    end
  end

  def numerical_input_gradient(row, column)
    original = @inputs[row][column]
    finite_difference(original) { |value| @inputs[row][column] = value }
  end

  def assert_input_gradients(analytical, numerical)
    analytical.each_index do |i|
      analytical[i].each_index { |j| assert_in_delta numerical[i][j], analytical[i][j], 1e-6 }
    end
  end

  def test_weight_gradient_matches_finite_difference
    @layer.forward(@inputs)
    analytical = @layer.backward(@inputs, @upstream)[:weight_gradients]
    %i[q k v o].each { |name| assert_weight_gradient(name, analytical) }
  end

  def assert_weight_gradient(name, analytical)
    numeric = finite_difference(@layer.weights[name][0][0]) do |value|
      @layer.weights[name][0][0] = value
    end
    assert_in_delta numeric, analytical[name][0][0], 1e-6
  end

  def finite_difference(original)
    epsilon = 1e-6
    yield(original + epsilon)
    plus = loss(@inputs)
    yield(original - epsilon)
    minus = loss(@inputs)
    (plus - minus) / (2 * epsilon)
  ensure
    yield(original)
  end

  def test_backward_requires_matching_forward
    assert_raises(ArgumentError) { @layer.backward(@inputs, @upstream) }
    @layer.forward(@inputs)
    assert_raises(ArgumentError) { @layer.backward([[@inputs[0][0], 0, 0], @inputs[1]], @upstream) }
  end
end
