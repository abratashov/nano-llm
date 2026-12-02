# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/data/dataset'
require_relative '../../lib/data/answer_retriever'

class AnswerRetrieverTest < Minitest::Test
  def setup
    @dataset = NanoLLM::Dataset.new([soul_record, justice_record])
    @retriever = NanoLLM::AnswerRetriever.new(dataset: @dataset)
  end

  def soul_record
    {
      'id' => 'soul',
      'messages' => [
        { 'role' => 'user', 'content' => 'What is the soul?' },
        { 'role' => 'assistant',
          'content' => "In Plato's philosophy, the soul is central to a person's life and reason." }
      ]
    }
  end

  def justice_record
    {
      'id' => 'justice',
      'messages' => [
        { 'role' => 'user', 'content' => 'What is justice?' },
        { 'role' => 'assistant', 'content' => 'Plato connects justice with an orderly harmony in the city and soul.' },
        { 'role' => 'user', 'content' => 'And in a person?' },
        { 'role' => 'assistant', 'content' => 'Reason, spirit, and desire work together in a balanced order.' }
      ]
    }
  end

  def test_retrieves_an_exact_question_independent_of_case_and_punctuation
    result = @retriever.retrieve('WHAT IS THE SOUL?!')

    assert_equal "In Plato's philosophy, the soul is central to a person's life and reason.", result.answer
    assert_equal 1.0, result.similarity
  end

  def test_retrieves_a_follow_up_question
    result = @retriever.retrieve('And in a person?')

    assert_equal 'Reason, spirit, and desire work together in a balanced order.', result.answer
  end

  def test_retrieves_a_unique_concept_mentioned_in_an_answer
    result = @retriever.retrieve('harmony')

    assert_equal 'Plato connects justice with an orderly harmony in the city and soul.', result.answer
  end

  def test_does_not_guess_for_broad_or_ambiguous_questions
    assert_nil @retriever.retrieve('What does Plato think?')
    assert_nil @retriever.retrieve('Plato')
  end

  def test_rejects_invalid_similarity_threshold
    assert_raises(ArgumentError) do
      NanoLLM::AnswerRetriever.new(dataset: @dataset, minimum_similarity: 1.1)
    end
  end
end
