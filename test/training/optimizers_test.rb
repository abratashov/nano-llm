# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/training/optimizers'

class OptimizersTest < Minitest::Test
  def test_adam_updates_parameters_and_tracks_steps
    params = { weight: 1.0 }
    optimizer = NanoLLM::Adam.new(learning_rate: 0.1)
    optimizer.step(params, { weight: 0.5 })
    assert_operator params[:weight], :<, 1.0
    assert_equal 1, optimizer.steps
    optimizer.step(params, { weight: 0.5 })
    assert_equal 2, optimizer.steps
  end

  def test_adamw_applies_weight_decay
    params = { weight: 1.0 }
    NanoLLM::AdamW.new(learning_rate: 0.1, weight_decay: 0.1).step(params, { weight: 0.0 })
    assert_operator params[:weight], :<, 1.0
  end

  def test_rejects_invalid_optimizer_values
    assert_raises(ArgumentError) { NanoLLM::Adam.new(beta1: 1.0) }
    assert_raises(ArgumentError) { NanoLLM::AdamW.new(weight_decay: -1) }
    assert_raises(ArgumentError) { NanoLLM::Adam.new(learning_rate: 0) }
  end
end
