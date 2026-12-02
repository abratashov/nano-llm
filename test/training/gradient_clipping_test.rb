# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/training/trainer'
require_relative '../../lib/training/sgd'

class GradientClippingTest < Minitest::Test
  class Model
    attr_reader :parameters, :last_gradient

    def initialize
      @parameters = { weight: [0.0, 0.0] }
    end

    def forward(_tokens)
      [[0.0, 0.0]]
    end

    def backward(_gradient)
      { weight: [3.0, 4.0] }
    end
  end

  class Loss
    def forward(_logits, _tokens) = 1.0
    def backward(_logits, _tokens) = [[1.0, 1.0]]
  end

  def build_trainer(clip)
    model = Model.new
    trainer = NanoLLM::Trainer.new(model: model, loss_function: Loss.new,
                                   optimizer: NanoLLM::SGD.new(learning_rate: 1.0), epochs: 1, gradient_clip_norm: clip)
    [trainer, model]
  end

  def test_clips_global_gradient_norm
    trainer, model = build_trainer(2.0)
    metrics = trainer.fit([[1, 2]])
    assert_clipped_weights(model)
    assert_clip_metrics(metrics.first)
  end

  def assert_clipped_weights(model)
    assert_in_delta(-1.2, model.parameters[:weight][0], 1e-12)
    assert_in_delta(-1.6, model.parameters[:weight][1], 1e-12)
  end

  def assert_clip_metrics(metrics)
    assert_equal 1, metrics[:clipped_gradients]
    assert_equal 5.0, metrics[:gradient_norm]
    assert_equal 2.0, metrics[:gradient_clip_norm]
  end

  def test_does_not_change_gradients_below_threshold
    trainer, model = build_trainer(5.0)
    trainer.fit([[1, 2]])
    assert_equal [-3.0, -4.0], model.parameters[:weight]
  end

  def test_clipping_can_be_disabled
    trainer, model = build_trainer(nil)
    metrics = trainer.fit([[1, 2]])
    assert_equal [-3.0, -4.0], model.parameters[:weight]
    assert_equal 0, metrics.first[:clipped_gradients]
  end

  def test_rejects_invalid_clip_threshold
    assert_raises(ArgumentError) { build_trainer(0) }
    assert_raises(ArgumentError) { build_trainer(Float::INFINITY) }
  end
end
