# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/core/vector'

class VectorTest < Minitest::Test
  def test_add
    assert_equal [5, 7, 9], NanoLLM::Vector.add([1, 2, 3], [4, 5, 6])
  end

  def test_subtract
    assert_equal [-3, -3, -3], NanoLLM::Vector.subtract([1, 2, 3], [4, 5, 6])
  end

  def test_scale
    assert_equal [2, 4, 6], NanoLLM::Vector.scale([1, 2, 3], 2)
  end

  def test_dot_product
    assert_equal 32, NanoLLM::Vector.dot([1, 2, 3], [4, 5, 6])
  end

  def test_dot_rejects_mismatched_lengths
    assert_raises(ArgumentError) { NanoLLM::Vector.dot([1], [1, 2]) }
  end

  def test_add_scaled_mutates_target
    target = [1, 2]

    assert_same target, NanoLLM::Vector.add_scaled!(target, [3, 4], 0.5)
    assert_equal [2.5, 4.0], target
  end

  def test_sum
    assert_equal 6, NanoLLM::Vector.sum([1, 2, 3])
  end

  def test_magnitude
    assert_in_delta 5.0, NanoLLM::Vector.magnitude([3, 4]), 1e-10
  end

  def test_rejects_mismatched_lengths
    assert_raises(ArgumentError) { NanoLLM::Vector.add([1], [1, 2]) }
  end
end
