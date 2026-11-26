require "minitest/autorun"
require_relative "../lib/trainer"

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
    assert_equal [{ epoch: 1, loss: 1.5 }, { epoch: 2, loss: 1.5 }], history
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

  def test_rejects_empty_dataset
    assert_raises(ArgumentError) { @trainer.fit([]) }
  end

  def test_rejects_invalid_sequences
    assert_raises(ArgumentError) { @trainer.fit([[1]]) }
    assert_raises(ArgumentError) { @trainer.fit([[1, "x"]]) }
  end

  def test_rejects_invalid_epochs
    assert_raises(ArgumentError) { NanoLLM::Trainer.new(model: @model, loss_function: @loss, epochs: 0) }
  end
end
