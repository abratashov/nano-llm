require "minitest/autorun"
require_relative "../lib/multi_head_attention"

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
    result = @layer.backward(@inputs, @upstream)
    assert_equal [2, 4], [result[:input_gradient].length, result[:input_gradient].first.length]
    assert_equal 2, result[:weight_gradients][:heads].length
    result[:weight_gradients][:heads].each do |head|
      %i[q k v].each do |name|
        assert_equal [4, 2], [head[name].length, head[name].first.length]
      end
    end
    assert_equal [4, 4], [result[:weight_gradients][:output].length,
                           result[:weight_gradients][:output].first.length]
  end

  def test_input_gradient_matches_finite_difference
    @layer.forward(@inputs)
    analytical = @layer.backward(@inputs, @upstream)[:input_gradient]
    epsilon = 1e-6
    numerical = @inputs.each_with_index.map do |row, i|
      row.each_with_index.map do |value, j|
        plus = @inputs.map(&:dup); minus = @inputs.map(&:dup)
        plus[i][j] = value + epsilon; minus[i][j] = value - epsilon
        (loss(plus) - loss(minus)) / (2 * epsilon)
      end
    end
    analytical.each_index do |i|
      analytical[i].each_index { |j| assert_in_delta numerical[i][j], analytical[i][j], 1e-6 }
    end
  end

  def test_head_and_output_weight_gradients_match_finite_difference
    @layer.forward(@inputs)
    analytical = @layer.backward(@inputs, @upstream)[:weight_gradients]
    epsilon = 1e-6
    original = @layer.weights[:heads][1][:k][2][1]
    @layer.weights[:heads][1][:k][2][1] = original + epsilon
    plus = loss(@inputs)
    @layer.weights[:heads][1][:k][2][1] = original - epsilon
    minus = loss(@inputs)
    @layer.weights[:heads][1][:k][2][1] = original
    assert_in_delta (plus - minus) / (2 * epsilon), analytical[:heads][1][:k][2][1], 1e-6

    original = @layer.weights[:output][1][2]
    @layer.weights[:output][1][2] = original + epsilon
    plus = loss(@inputs)
    @layer.weights[:output][1][2] = original - epsilon
    minus = loss(@inputs)
    @layer.weights[:output][1][2] = original
    assert_in_delta (plus - minus) / (2 * epsilon), analytical[:output][1][2], 1e-6
  end

  def test_backward_requires_matching_forward_and_valid_gradient
    assert_raises(ArgumentError) { @layer.backward(@inputs, @upstream) }
    @layer.forward(@inputs)
    assert_raises(ArgumentError) { @layer.backward(@inputs, [[1.0]]) }
    changed = @inputs.map(&:dup); changed[0][0] += 1
    assert_raises(ArgumentError) { @layer.backward(changed, @upstream) }
  end
end
