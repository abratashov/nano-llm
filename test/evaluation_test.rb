require "minitest/autorun"
require_relative "../lib/evaluation"

class EvaluationTest < Minitest::Test
  class FixedModel
    def forward(tokens)
      Array.new(tokens.length) { [0.0, 2.0, 0.0] }
    end
  end

  class FixedLoss
    def forward(logits, tokens)
      0.5
    end
  end

  def test_returns_mean_loss_perplexity_and_example_count
    result = NanoLLM::Evaluation.new(model: FixedModel.new, loss_function: FixedLoss.new)
      .evaluate([[0, 1], [1, 2]])

    assert_in_delta 0.5, result[:loss], 1e-12
    assert_in_delta Math.exp(0.5), result[:perplexity], 1e-12
    assert_equal 2, result[:examples]
  end

  def test_rejects_empty_sequences
    evaluation = NanoLLM::Evaluation.new(model: FixedModel.new, loss_function: FixedLoss.new)
    assert_raises(ArgumentError) { evaluation.evaluate([]) }
  end
end
