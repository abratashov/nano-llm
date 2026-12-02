# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/training/trainer'

class TrainerTest < Minitest::Test
  class Model
    attr_reader :calls

    def initialize
      @calls = []
    end

    def forward(tokens)
      @calls << tokens
      Array.new(tokens.length - 1) { [0.0, 0.0, 0.0] }
    end
  end

  class Loss
    attr_reader :calls

    def initialize
      @calls = []
    end

    def forward(logits, tokens)
      @calls << [logits, tokens]
      1.5
    end
  end

  def setup
    @model = Model.new
    @loss = Loss.new
    @trainer = NanoLLM::Trainer.new(model: @model, loss_function: @loss, epochs: 2)
  end

  def test_returns_epoch_loss_history
    history = @trainer.fit([[1, 2, 3], [2, 1, 0]])
    assert_equal([1, 2], history.map { |item| item[:epoch] })
    assert_equal([1.5, 1.5], history.map { |item| item[:loss] })
    assert(history.all? { |item| item[:gradient_norm].nil? && item[:learning_rate].nil? })
  end

  def test_calls_model_and_loss_for_each_sequence_each_epoch
    @trainer.fit([[1, 2], [2, 1]])
    assert_equal 4, @model.calls.length
    assert_equal 4, @loss.calls.length
  end

  def test_epoch_callback
    received = []
    @trainer.fit([[0, 1]]) { |metrics| received << metrics }
    assert_equal 2, received.length
    assert_equal 1, received.first[:epoch]
  end

  class TrainableModel
    attr_reader :parameters, :gradients_seen

    def initialize
      @parameters = { weight: 0.0 }
      @gradients_seen = []
    end

    def forward(tokens) = tokens
    def backward(_gradient) = { weight: 1.0 }
  end

  class TrainableLoss
    def forward(_logits, _tokens) = 1.0
    def backward(_logits, _tokens) = 0.0
  end

  class RecordingOptimizer
    attr_reader :steps

    def initialize
      @steps = []
    end

    def step(_parameters, gradients)
      @steps << gradients
    end
  end

  def test_mini_batch_updates_once_per_batch_including_partial_batch
    model = TrainableModel.new
    optimizer = RecordingOptimizer.new
    trainer = NanoLLM::Trainer.new(model: model, loss_function: TrainableLoss.new,
                                   optimizer: optimizer, epochs: 1, batch_size: 2, seed: 7)
    history = trainer.fit([[1, 2], [2, 3], [3, 4]])
    assert_batch_updates(optimizer, history)
  end

  def assert_batch_updates(optimizer, history)
    assert_equal 2, optimizer.steps.length
    assert_equal({ weight: 1.0 }, optimizer.steps.first)
    assert_equal({ weight: 1.0 }, optimizer.steps.last)
    assert_equal 2, history.first[:optimizer_steps]
    assert_equal 2, history.first[:batch_size]
  end

  def test_records_finite_non_negative_training_stage_timings
    trainer = NanoLLM::Trainer.new(model: TrainableModel.new, loss_function: TrainableLoss.new,
                                   optimizer: RecordingOptimizer.new, epochs: 1, batch_size: 2)

    trainer.fit([[1, 2], [2, 3]])

    assert_equal %i[model_forward_seconds backward_pass_seconds optimizer_step_seconds
                    gradient_accumulation_seconds training_seconds].sort, trainer.timings.keys.sort
    assert(trainer.timings.values.all? { |seconds| seconds.is_a?(Float) && seconds.finite? && seconds >= 0 })
  end

  def test_rejects_invalid_batch_size
    assert_raises(ArgumentError) do
      NanoLLM::Trainer.new(model: @model, loss_function: @loss, batch_size: 0)
    end
  end

  def test_rejects_empty_dataset
    assert_raises(ArgumentError) { @trainer.fit([]) }
  end

  def test_rejects_invalid_sequences
    assert_raises(ArgumentError) { @trainer.fit([[1]]) }
    assert_raises(ArgumentError) { @trainer.fit([[1, 'x']]) }
  end

  def test_rejects_invalid_epochs
    assert_raises(ArgumentError) { NanoLLM::Trainer.new(model: @model, loss_function: @loss, epochs: 0) }
  end
end
