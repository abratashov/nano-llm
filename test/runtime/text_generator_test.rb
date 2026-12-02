# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/runtime/text_generator'

class TextGeneratorTest < Minitest::Test
  class FixedModel
    attr_reader :vocab_size, :contexts

    def initialize(rows, vocab_size: 4)
      @rows = rows
      @vocab_size = vocab_size
      @contexts = []
    end

    def forward(tokens)
      @contexts << tokens.dup
      Array.new(tokens.length) { @rows }
    end
  end

  def test_greedy_generation_appends_highest_logit_token
    model = FixedModel.new([0.1, 0.2, 2.0, 0.0])
    result = NanoLLM::TextGenerator.new(model: model).generate(prompt: [0, 1], max_new_tokens: 3)
    assert_equal [0, 1, 2, 2, 2], result
  end

  def test_stops_after_eos_token
    model = FixedModel.new([0.0, 0.0, 0.0, 3.0])
    result = NanoLLM::TextGenerator.new(model: model).generate(prompt: [0], max_new_tokens: 5, eos_token_id: 3)
    assert_equal [0, 3], result
  end

  def test_stops_when_stop_condition_is_met
    model = FixedModel.new([0.0, 0.0, 3.0, 0.0])
    stop_condition = ->(new_ids) { new_ids.length == 2 }

    result = NanoLLM::TextGenerator.new(model: model).generate(
      prompt: [0], max_new_tokens: 5, stop_condition: stop_condition
    )

    assert_equal [0, 2, 2], result
  end

  def test_disallowed_token_ids_are_never_generated
    model = FixedModel.new([0.0, 1.0, 3.0, 4.0])

    result = NanoLLM::TextGenerator.new(model: model).generate(
      prompt: [0], max_new_tokens: 2, disallowed_token_ids: [3]
    )

    assert_equal [0, 2, 2], result
  end

  def test_context_length_truncates_model_input
    model = FixedModel.new([0.0, 1.0, 0.0, 0.0])
    NanoLLM::TextGenerator.new(model: model, context_length: 2).generate(prompt: [0, 1, 2], max_new_tokens: 1)
    assert_equal [1, 2], model.contexts.first
  end

  def test_sampling_is_reproducible_with_same_seed
    model_a = FixedModel.new([0.0, 1.0, 2.0, 3.0])
    model_b = FixedModel.new([0.0, 1.0, 2.0, 3.0])
    options = { prompt: [0], max_new_tokens: 20, strategy: :sample, temperature: 0.8, top_k: 3 }
    result_a = NanoLLM::TextGenerator.new(model: model_a, seed: 17).generate(**options)
    result_b = NanoLLM::TextGenerator.new(model: model_b, seed: 17).generate(**options)
    assert_equal result_a, result_b
  end

  def test_rejects_invalid_prompt_and_options
    generator = NanoLLM::TextGenerator.new(model: FixedModel.new([0.0, 1.0, 0.0, 0.0]))
    assert_raises(ArgumentError) { generator.generate(prompt: [], max_new_tokens: 1) }
    assert_raises(ArgumentError) { generator.generate(prompt: [0], max_new_tokens: -1) }
    assert_raises(ArgumentError) { generator.generate(prompt: [0], max_new_tokens: 1, strategy: :beam) }
    assert_raises(ArgumentError) { generator.generate(prompt: [0], max_new_tokens: 1, top_k: 5) }
  end

  def test_top_p_sampling_is_reproducible
    model_a = FixedModel.new([4.0, 3.0, 2.0, 1.0])
    model_b = FixedModel.new([4.0, 3.0, 2.0, 1.0])
    options = { prompt: [0], max_new_tokens: 20, strategy: :sample, top_p: 0.7 }
    assert_equal NanoLLM::TextGenerator.new(model: model_a, seed: 9).generate(**options),
                 NanoLLM::TextGenerator.new(model: model_b, seed: 9).generate(**options)
  end

  def test_repetition_penalty_can_change_greedy_choice
    model = FixedModel.new([2.0, 1.8, 0.0, 0.0])
    result = NanoLLM::TextGenerator.new(model: model).generate(prompt: [0], max_new_tokens: 1, repetition_penalty: 2.0)
    assert_equal [0, 1], result
  end

  def test_rejects_invalid_top_p_and_repetition_penalty
    generator = NanoLLM::TextGenerator.new(model: FixedModel.new([0.0, 1.0, 0.0, 0.0]))
    assert_raises(ArgumentError) { generator.generate(prompt: [0], max_new_tokens: 1, top_p: 0.0) }
    assert_raises(ArgumentError) { generator.generate(prompt: [0], max_new_tokens: 1, top_p: 1.1) }
    assert_raises(ArgumentError) { generator.generate(prompt: [0], max_new_tokens: 1, repetition_penalty: 0.5) }
  end
end
