require "minitest/autorun"
require_relative "../lib/layer_norm"

class LayerNormTest < Minitest::Test
  def test_normalizes_each_row
    result = NanoLLM::LayerNorm.new(dim: 3).forward([[1.0, 2.0, 3.0]])
    assert_in_delta(-1.2247, result[0][0], 1e-3)
    assert_in_delta(0.0, result[0][1], 1e-3)
    assert_in_delta(1.2247, result[0][2], 1e-3)
  end

  def test_constant_row_is_finite
    result = NanoLLM::LayerNorm.new(dim: 2).forward([[5.0, 5.0]])
    assert_equal [[0.0, 0.0]], result
  end

  def test_preserves_shape
    result = NanoLLM::LayerNorm.new(dim: 2).forward([[1.0, 2.0], [3.0, 4.0]])
    assert_equal [2, 2], [result.length, result.first.length]
  end

  def test_rejects_invalid_dimension
    assert_raises(ArgumentError) { NanoLLM::LayerNorm.new(dim: 0) }
  assert_raises(ArgumentError) { NanoLLM::LayerNorm.new(dim: 2).forward([[1.0]]) }
  assert_raises(ArgumentError) { NanoLLM::LayerNorm.new(dim: 2).forward([[1.0, "x"]]) }
  assert_raises(ArgumentError) { NanoLLM::LayerNorm.new(dim: 2, epsilon: 0) }
  assert_raises(ArgumentError) { NanoLLM::LayerNorm.new(dim: 2, epsilon: -1) }
  end
end
