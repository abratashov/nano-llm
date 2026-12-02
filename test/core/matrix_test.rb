# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/core/matrix'

class MatrixTest < Minitest::Test
  def test_shape
    assert_equal [2, 3], NanoLLM::Matrix.shape([[1, 2, 3], [4, 5, 6]])
  end

  def test_add
    assert_equal [[6, 8], [10, 12]], NanoLLM::Matrix.add([[1, 2], [3, 4]], [[5, 6], [7, 8]])
  end

  def test_subtract
    assert_equal [[-4, -4], [-4, -4]], NanoLLM::Matrix.subtract([[1, 2], [3, 4]], [[5, 6], [7, 8]])
  end

  def test_scale
    assert_equal [[2, 4], [6, 8]], NanoLLM::Matrix.scale([[1, 2], [3, 4]], 2)
  end

  def test_transpose
    assert_equal [[1, 4], [2, 5], [3, 6]], NanoLLM::Matrix.transpose([[1, 2, 3], [4, 5, 6]])
  end

  def test_multiply
    assert_equal [[58, 64], [139, 154]], NanoLLM::Matrix.multiply([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]])
  end

  def test_rejects_incompatible_dimensions
    assert_raises(ArgumentError) { NanoLLM::Matrix.multiply([[1, 2]], [[1, 2]]) }
  end

  def test_rejects_ragged_matrix
    assert_raises(ArgumentError) { NanoLLM::Matrix.shape([[1, 2], [3]]) }
  end
end
