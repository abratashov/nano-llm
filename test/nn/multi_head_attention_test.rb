# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/nn/multi_head_attention'

class MultiHeadAttentionBackpropTest < Minitest::Test
  def setup
    @layer = NanoLLM::MultiHeadAttention.new(embedding_dim: 4, num_heads: 2, seed: 7)
    @inputs = [[0.2, -0.1, 0.4, 0.3], [0.3, 0.5, -0.2, 0.1]]
    @upstream = [[0.1, -0.3, 0.2, 0.15], [-0.2, 0.4, 0.3, -0.1]]
  end

  def loss(inputs)
    output = @layer.forward(inputs)
    output.each_index.sum { |i| output[i].each_index.sum { |j| output[i][j] * @upstream[i][j] } }
  end

  def test_backward_shapes
    @layer.forward(@inputs)
    assert_gradient_shapes(@layer.backward(@inputs, @upstream))
  end

  def assert_gradient_shapes(result)
    gradients = result[:weight_gradients]
    assert_equal [2, 4], [result[:input_gradient].length, result[:input_gradient].first.length]
    assert_equal 2, gradients[:heads].length
    gradients[:heads].each { |head| assert_head_gradient_shapes(head) }
    assert_output_gradient_shape(gradients[:output])
  end

  def assert_output_gradient_shape(output)
    assert_equal [4, 4], [output.length, output.first.length]
  end

  def assert_head_gradient_shapes(head)
    %i[q k v].each { |name| assert_equal [4, 2], [head[name].length, head[name].first.length] }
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

  def test_head_weight_gradient_matches_finite_difference
    analytical = weight_gradients
    numeric = finite_difference(head_weight) { |value| self.head_weight = value }
    assert_in_delta numeric, head_gradient(analytical), 1e-6
  end

  def test_output_weight_gradient_matches_finite_difference
    analytical = weight_gradients
    numeric = finite_difference(output_weight) { |value| self.output_weight = value }
    assert_in_delta numeric, output_gradient(analytical), 1e-6
  end

  def weight_gradients
    @layer.forward(@inputs)
    @layer.backward(@inputs, @upstream)[:weight_gradients]
  end

  def head_weight
    @layer.weights[:heads][1][:k][2][1]
  end

  def head_weight=(value)
    @layer.weights[:heads][1][:k][2][1] = value
  end

  def head_gradient(gradients)
    gradients[:heads][1][:k][2][1]
  end

  def output_weight
    @layer.weights[:output][1][2]
  end

  def output_weight=(value)
    @layer.weights[:output][1][2] = value
  end

  def output_gradient(gradients)
    gradients[:output][1][2]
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

  def test_backward_requires_matching_forward_and_valid_gradient
    assert_raises(ArgumentError) { @layer.backward(@inputs, @upstream) }
    @layer.forward(@inputs)
    assert_raises(ArgumentError) { @layer.backward(@inputs, [[1.0]]) }
    changed = @inputs.map(&:dup)
    changed[0][0] += 1
    assert_raises(ArgumentError) { @layer.backward(changed, @upstream) }
  end
end
