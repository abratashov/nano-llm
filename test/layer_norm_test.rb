require "minitest/autorun"
require_relative "../lib/layer_norm"

class LayerNormTest < Minitest::Test
  def setup
    @layer = NanoLLM::LayerNorm.new(dim: 3)
    @layer.gamma.replace([1.2, 0.8, -0.5])
    @layer.beta.replace([0.1, -0.2, 0.3])
    @inputs = [[0.2, -0.4, 1.1], [1.0, 0.5, -0.2]]
    @upstream = [[0.3, -0.7, 0.2], [-0.1, 0.4, 0.8]]
  end

  def objective
    @layer.forward(@inputs).each_with_index.sum do |row, i|
      row.zip(@upstream[i]).sum { |a, b| a * b }
    end
  end

  def test_forward_and_backward_shapes
    assert_equal [3, 3], @layer.forward(@inputs).map(&:length)
    result = @layer.backward(@inputs, @upstream)
    assert_equal [3, 3], result[:input_gradient].map(&:length)
    assert_equal 3, result[:gamma_gradient].length
    assert_equal 3, result[:beta_gradient].length
  end

  def test_input_gradient_matches_finite_difference
    result = @layer.backward(@inputs, @upstream)
    original = @inputs[0][1]
    h = 1e-5
    @inputs[0][1] = original + h
    plus = objective
    @inputs[0][1] = original - h
    minus = objective
    @inputs[0][1] = original
    numeric = (plus - minus) / (2 * h)
    assert_in_delta numeric, result[:input_gradient][0][1], 1e-5
  end

  def test_gamma_and_beta_gradients_match_finite_difference
    result = @layer.backward(@inputs, @upstream)
    h = 1e-5
    original = @layer.gamma[1]
    @layer.gamma[1] = original + h
    plus = objective
    @layer.gamma[1] = original - h
    minus = objective
    @layer.gamma[1] = original
    assert_in_delta (plus - minus) / (2 * h), result[:gamma_gradient][1], 1e-5

    original = @layer.beta[2]
    @layer.beta[2] = original + h
    plus = objective
    @layer.beta[2] = original - h
    minus = objective
    @layer.beta[2] = original
    assert_in_delta (plus - minus) / (2 * h), result[:beta_gradient][2], 1e-5
  end

  def test_rejects_mismatched_gradient
    assert_raises(ArgumentError) { @layer.backward(@inputs, [[1.0, 2.0]]) }
  end
end
