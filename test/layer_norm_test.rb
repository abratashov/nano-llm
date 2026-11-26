require "minitest/autorun"
require_relative "../lib/layer_norm"

class LayerNormTest < Minitest::Test
  def test_normalizes_each_row
    result = NanoLLM::LayerNorm.new(dim: 3).forward([[1.0, 2.0, 3.0]])
    assert_in_delta(-1.2247, result[0][0], 1e-3)
    assert_in_delta(0.0, result[0][1], 1e-3)
    assert_in_delta(1.2247, result[0][2], 1e-3)
  end


  def test_preserves_shape
    result = NanoLLM::LayerNorm.new(dim: 2).forward([[1.0, 2.0], [3.0, 4.0]])
    assert_equal [2, 2], result.map(&:length)
  end

  def test_constant_row_is_finite
    result = NanoLLM::LayerNorm.new(dim: 2).forward([[4.0, 4.0]])
    assert result.flatten.all?(&:finite?)
  end

  def test_rejects_invalid_dimension
    norm = NanoLLM::LayerNorm.new(dim: 3)
    assert_raises(ArgumentError) { norm.forward([[1, "invalid", 3]]) }
    assert_raises(ArgumentError) { norm.forward([[1, 2]]) }
    assert_raises(ArgumentError) { norm.forward("invalid") }
  end
end
