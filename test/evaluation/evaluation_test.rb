# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/evaluation/evaluation'

class EvaluationTest < Minitest::Test
  class FixedModel
    def forward(tokens)
      Array.new(tokens.length) { [0.0, 2.0, 0.0] }
    end
  end

  class FixedLoss
    def forward(_logits, _tokens)
      0.5
    end
  end

  def test_returns_mean_loss_perplexity_and_example_count
    result = NanoLLM::Evaluation.new(model: FixedModel.new, loss_function: FixedLoss.new)
                                .evaluate([[0, 1], [1, 2]])

    assert_in_delta 0.5, result[:loss], 1e-12
    assert_in_delta Math.exp(0.5), result[:perplexity], 1e-12
    assert_equal 2, result[:examples]
    assert_in_delta 0.5, result[:token_accuracy], 1e-12
    assert_equal 2, result[:target_tokens]
  end

  class CountedLoss
    def forward(_logits, _tokens)
      0.0
    end

    def loss_sum_and_count(_logits, tokens)
      count = tokens.length - 1
      { loss_sum: count == 1 ? 2.0 : 12.0, target_count: count }
    end
  end

  def test_reports_token_weighted_loss_and_target_count
    result = NanoLLM::Evaluation.new(model: FixedModel.new, loss_function: CountedLoss.new)
                                .evaluate([[0, 1], [1, 2, 0, 1]])

    assert_in_delta 3.5, result[:loss], 1e-12
    assert_in_delta 3.5, result[:token_weighted_loss], 1e-12
    assert_in_delta 3.0, result[:mean_example_loss], 1e-12
    assert_equal 4, result[:target_tokens]
    assert_in_delta Math.exp(3.5), result[:perplexity], 1e-12
  end

  def test_rejects_empty_sequences
    evaluation = NanoLLM::Evaluation.new(model: FixedModel.new, loss_function: FixedLoss.new)
    assert_raises(ArgumentError) { evaluation.evaluate([]) }
  end

  class MaskedCountedLoss
    def forward(_logits, _tokens, target_mask: nil)
      _ = target_mask
      2.0
    end

    def loss_sum_and_count(_logits, tokens, target_mask:)
      sum = 0.0
      count = 0
      (0...(tokens.length - 1)).each do |position|
        next unless target_mask[position + 1]

        sum += 2.0
        count += 1
      end
      { loss_sum: sum, target_count: count }
    end
  end

  def test_masks_user_targets_in_loss_accuracy_and_count
    model = Object.new
    def model.forward(_tokens)
      [[0.0, 2.0, 0.0], [0.0, 2.0, 0.0], [0.0, 2.0, 0.0]]
    end
    result = NanoLLM::Evaluation.new(model: model, loss_function: MaskedCountedLoss.new)
                                .evaluate([{ tokens: [0, 1, 2], target_mask: [false, false, true] }])

    assert_in_delta 2.0, result[:loss], 1e-12
    assert_equal 1, result[:target_tokens]
    assert_equal 0.0, result[:token_accuracy]
    assert_equal 'assistant_only', result[:metric_scope]
  end
end
