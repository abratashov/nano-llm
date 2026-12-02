# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/data/tokenizer'
require_relative '../../lib/runtime/chat_session'
require_relative '../../lib/data/dataset'
require_relative '../../lib/data/answer_retriever'

class ChatSessionTest < Minitest::Test
  class StubGenerator
    attr_reader :prompts, :requested_lengths

    def initialize(tokenizer, replies)
      @tokenizer = tokenizer
      @replies = replies
      @prompts = []
      @requested_lengths = []
    end

    def generate(prompt:, max_new_tokens:, **options)
      @prompts << prompt.dup
      @requested_lengths << max_new_tokens
      generated = prompt + @tokenizer.encode(@replies.shift)
      eos_token_id = options[:eos_token_id]
      eos_token_id ? generated + [eos_token_id] : generated
    end
  end

  def setup
    @tokenizer = NanoLLM::Tokenizer.new.build(['hello world how are you fine thanks there i am'])
    @generator = StubGenerator.new(@tokenizer, ['hello there', 'i am fine', 'thanks'])
    @session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, max_history_turns: 2)
  end

  def test_reply_adds_user_and_assistant_to_history
    assert_equal 'hello there', @session.reply('hello')
    assert_equal [{ role: 'user', content: 'hello' }, { role: 'assistant', content: 'hello there' }], @session.history
  end

  def test_custom_answer_length_is_forwarded_to_generator
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, max_new_tokens: 3)

    session.reply('hello')

    assert_equal [3], @generator.requested_lengths
  end

  def test_response_size_returns_exactly_the_requested_number_of_words
    answer = reply_with_size(5, 'hello, there how are you fine thanks')
    assert_equal 'hello there how are you', answer
    assert_equal 5, answer.split.length
  end

  def test_response_size_fails_explicitly_if_generation_is_too_short
    error = assert_raises(RuntimeError) { reply_with_size(2, 'hello') }
    assert_match(/ended before reaching the requested 2 words/, error.message)
  end

  def reply_with_size(size, generated_text)
    generator = StubGenerator.new(@tokenizer, [generated_text])
    NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: generator, response_size: size).reply('hello')
  end

  def test_prompt_contains_prior_turns
    @session.reply('hello')
    @session.reply('how are you')
    assert_prior_turns_in_prompt
  end

  def assert_prior_turns_in_prompt
    prompt = @tokenizer.decode(@generator.prompts.last)
    assert_includes prompt, 'hello'
    assert_includes prompt, 'hello there'
    assert_includes prompt, 'how are you'
  end

  def test_reset_each_message_uses_fresh_context
    session = reset_session
    session.reply('hello')
    session.reply('how are you')
    assert_fresh_context(session)
  end

  def reset_session
    NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, reset_each_message: true)
  end

  def assert_fresh_context(session)
    prompt = @tokenizer.decode(@generator.prompts.last)
    refute_includes prompt, 'hello there'
    assert_includes prompt, 'how are you'
    assert_equal [
      { role: 'user', content: 'how are you' },
      { role: 'assistant', content: 'i am fine' }
    ], session.history
  end

  def test_reset_clears_history
    @session.reply('hello')
    @session.reset
    assert_empty @session.history
  end

  def test_rejects_blank_message
    assert_raises(ArgumentError) { @session.reply('   ') }
    assert_empty @session.history
  end

  def test_limits_prompt_history_without_deleting_session_history
    @session.reply('hello')
    @session.reply('how are you')
    @session.reply('thanks')
    prompt = @tokenizer.decode(@generator.prompts.last)
    refute_includes prompt, 'hello there'
    assert_equal 6, @session.history.length
  end

  def test_system_prompt_is_included_in_generated_context
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, system_prompt: 'hello world')
    session.reply('hello')
    prompt = @tokenizer.decode(@generator.prompts.last)
    assert_includes prompt, 'hello world'
  end

  def test_context_budget_trims_old_turns
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, max_new_tokens: 5,
                                       context_length: 24)
    session.reply('hello')
    session.reply('how are you')
    session.reply('thanks')
    prompt = @generator.prompts.last
    assert_operator prompt.length, :<=, 19
    assert_equal 6, session.history.length
  end

  def test_rejects_invalid_context_length
    assert_raises(ArgumentError) do
      NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, context_length: 0)
    end
  end
end

class ChatSessionRetrievalTest < Minitest::Test
  def setup
    @tokenizer = NanoLLM::Tokenizer.new.build(['hello world how are you fine thanks there i am'])
    @generator = ChatSessionTest::StubGenerator.new(@tokenizer, ['hello there'])
    @retriever = NanoLLM::AnswerRetriever.new(dataset: NanoLLM::Dataset.new([soul_record]))
  end

  def test_retrieved_answer_bypasses_generation_and_is_recorded
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, retriever: @retriever)
    assert_equal soul_answer, session.reply('What is soul?')
    assert_empty @generator.prompts
    assert_equal 'assistant', session.history.last[:role]
  end

  def test_unmatched_query_uses_configured_safe_fallback
    session = NanoLLM::ChatSession.new(
      tokenizer: @tokenizer, generator: @generator, retriever: @retriever,
      fallback_response: 'Could you name a specific idea?'
    )
    assert_equal 'Could you name a specific idea?', session.reply('What does Plato think?')
    assert_empty @generator.prompts
  end

  def soul_record
    {
      'id' => 'soul',
      'messages' => [
        { 'role' => 'user', 'content' => 'What is the soul?' },
        { 'role' => 'assistant', 'content' => soul_answer }
      ]
    }
  end

  def soul_answer
    "The soul is central to a person's life and reason."
  end
end
