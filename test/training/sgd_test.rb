# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/training/sgd'

class SGDTest < Minitest::Test
  def test_updates_scalar_leaves_in_nested_parameter_tree
    parameters = { weights: [1.0, -2.0], bias: 0.5 }
    gradients = { weights: [0.5, -1.0], bias: 2.0 }

    result = NanoLLM::SGD.new(learning_rate: 0.1).step(parameters, gradients)

    assert_same parameters, result
    assert_in_delta 0.95, parameters[:weights][0], 1e-12
    assert_in_delta(-1.9, parameters[:weights][1], 1e-12)
    assert_in_delta 0.3, parameters[:bias], 1e-12
  end

  def test_updates_matrix_parameters
    parameters = [[1.0, 2.0], [3.0, 4.0]]
    gradients = [[0.1, 0.2], [0.3, 0.4]]

    NanoLLM::SGD.new(learning_rate: 0.5).step(parameters, gradients)

    assert_equal [[0.95, 1.9], [2.85, 3.8]], parameters
  end

  def test_rejects_invalid_learning_rate
    assert_raises(ArgumentError) { NanoLLM::SGD.new(learning_rate: 0) }
    assert_raises(ArgumentError) { NanoLLM::SGD.new(learning_rate: -0.1) }
    assert_raises(ArgumentError) { NanoLLM::SGD.new(learning_rate: Float::INFINITY) }
  end

  def test_rejects_shape_mismatch
    parameters = [1.0, 2.0]
    gradients = [0.1]

    assert_raises(ArgumentError) do
      NanoLLM::SGD.new.step(parameters, gradients)
    end
  end

  def test_rejects_non_numeric_leaves
    assert_raises(ArgumentError) do
      NanoLLM::SGD.new.step([1.0, 'bad'], [0.1, 0.2])
    end
  end

  def test_rejects_hash_key_mismatch
    assert_raises(ArgumentError) do
      NanoLLM::SGD.new.step({ weight: 1.0 }, { bias: 0.1 })
    end
  end
end
