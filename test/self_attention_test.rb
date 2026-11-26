require "minitest/autorun"
require_relative "../lib/self_attention"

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
    assert_equal @inputs.length, result[:input_gradient].length
    assert_equal 3, result[:input_gradient].first.length
    assert_equal %i[q k v o], result[:weight_gradients].keys
    result[:weight_gradients].each_value do |matrix|
      assert_equal [3, 3], [matrix.length, matrix.first.length]
    end
  end

  def test_input_gradient_matches_finite_difference
    @layer.forward(@inputs)
    analytical = @layer.backward(@inputs, @upstream)[:input_gradient]
    epsilon = 1e-6
    numerical = @inputs.map.with_index do |row, i|
      row.map.with_index do |value, j|
        plus = @inputs.map(&:dup); minus = @inputs.map(&:dup)
        plus[i][j] = value + epsilon; minus[i][j] = value - epsilon
        (loss(plus) - loss(minus)) / (2 * epsilon)
      end
    end
    analytical.each_index do |i|
      analytical[i].each_index { |j| assert_in_delta numerical[i][j], analytical[i][j], 1e-6 }
    end
  end

  def test_weight_gradient_matches_finite_difference
    @layer.forward(@inputs)
    analytical = @layer.backward(@inputs, @upstream)[:weight_gradients]
    epsilon = 1e-6
    %i[q k v o].each do |name|
      original = @layer.weights[name][0][0]
      @layer.weights[name][0][0] = original + epsilon
      plus = loss(@inputs)
      @layer.weights[name][0][0] = original - epsilon
      minus = loss(@inputs)
      @layer.weights[name][0][0] = original
      assert_in_delta (plus - minus) / (2 * epsilon), analytical[name][0][0], 1e-6
    end
  end

  def test_backward_requires_matching_forward
    assert_raises(ArgumentError) { @layer.backward(@inputs, @upstream) }
    @layer.forward(@inputs)
    assert_raises(ArgumentError) { @layer.backward([[@inputs[0][0], 0, 0], @inputs[1]], @upstream) }
  end
end
