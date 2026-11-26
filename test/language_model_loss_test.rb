require "minitest/autorun"
require_relative "../lib/language_model_loss"

class LanguageModelLossTest < Minitest::Test
  def test_calculates_next_token_cross_entropy
    logits = [[0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]
    tokens = [0, 1, 2]
    expected = -Math.log(Math.exp(2.0) / (Math.exp(2.0) + 2.0))
    assert_in_delta expected, NanoLLM::LanguageModelLoss.new.forward(logits, tokens), 1e-10
  end

  def test_averages_loss_across_positions
    logits = [[3.0, 0.0], [0.0, 3.0]]
    tokens = [0, 1, 0]
    loss = NanoLLM::LanguageModelLoss.new.forward(logits, tokens)
    assert_operator loss, :>, 0.0
    assert loss.finite?
  end

  def test_ignores_target_tokens_when_configured
    logits = [[1.0, 0.0], [0.0, 1.0]]
    tokens = [0, 1, 0]
    loss = NanoLLM::LanguageModelLoss.new(ignore_index: 1).forward(logits, tokens)
    expected = -Math.log(1.0 / (Math.exp(1.0) + 1.0))
    assert_in_delta expected, loss, 1e-10
  end

  def test_rejects_invalid_token_ids
    assert_raises(ArgumentError) do
      NanoLLM::LanguageModelLoss.new.forward([[0.0, 1.0]], [0, 2])
    end
  end


  def test_rejects_insufficient_logits
    assert_raises(ArgumentError) do
      NanoLLM::LanguageModelLoss.new.forward([], [0, 1])
    end
  end

  def test_rejects_inconsistent_logits_rows
    assert_raises(ArgumentError) do
      NanoLLM::LanguageModelLoss.new.forward([[0.0, 1.0], [1.0]], [0, 1, 0])
    end
  end

  def test_rejects_all_ignored_targets
    assert_raises(ArgumentError) do
      NanoLLM::LanguageModelLoss.new(ignore_index: 1).forward([[0.0, 1.0]], [0, 1])
    end
  end

  def test_gradient_matches_softmax_minus_one_hot
    logits = [[0.0, 2.0, 0.0], [1.0, 1.0, 1.0]]
    tokens = [0, 1, 2]
    gradient = NanoLLM::LanguageModelLoss.new.backward(logits, tokens)
    probabilities = [1.0 / (Math.exp(2.0) + 2.0), Math.exp(2.0) / (Math.exp(2.0) + 2.0), 1.0 / (Math.exp(2.0) + 2.0)]
    assert_in_delta probabilities[0] / 2.0, gradient[0][0], 1e-10
    assert_in_delta (probabilities[1] - 1.0) / 2.0, gradient[0][1], 1e-10
    assert_in_delta probabilities[2] / 2.0, gradient[0][2], 1e-10
  end

  def test_gradient_rows_sum_to_zero
    logits = [[1.0, 2.0, 3.0], [2.0, 1.0, 0.0]]
    gradient = NanoLLM::LanguageModelLoss.new.backward(logits, [0, 1, 2])
    gradient.each { |row| assert_in_delta 0.0, row.sum, 1e-10 }
  end

  def test_ignored_targets_have_zero_gradient
    logits = [[0.0, 1.0], [1.0, 0.0]]
    gradient = NanoLLM::LanguageModelLoss.new(ignore_index: 1).backward(logits, [0, 1, 0])
    assert_equal [0.0, 0.0], gradient[0]
    assert_operator gradient[1].map(&:abs).sum, :>, 0.0
  end


  def test_final_unused_row_has_zero_gradient
    logits = [[0.0, 1.0], [1.0, 0.0], [3.0, 2.0]]
    gradient = NanoLLM::LanguageModelLoss.new.backward(logits, [0, 1, 0])
    assert_equal [0.0, 0.0], gradient[2]
  end
end
