require "minitest/autorun"
require_relative "../lib/tokenizer"
require_relative "../lib/chat_session"
require_relative "../lib/dataset"
require_relative "../lib/answer_retriever"

class ChatSessionTest < Minitest::Test
  class StubGenerator
    attr_reader :prompts, :requested_lengths
    def initialize(tokenizer, replies)
      @tokenizer, @replies = tokenizer, replies
      @prompts = []
      @requested_lengths = []
    end
    def generate(prompt:, max_new_tokens:, strategy:, eos_token_id:, stop_condition: nil, disallowed_token_ids: [])
      @prompts << prompt.dup
      @requested_lengths << max_new_tokens
      generated = prompt + @tokenizer.encode(@replies.shift)
      eos_token_id ? generated + [eos_token_id] : generated
    end
  end

  def setup
    @tokenizer = NanoLLM::Tokenizer.new.build(["hello world how are you fine thanks there i am"])
    @generator = StubGenerator.new(@tokenizer, ["hello there", "i am fine", "thanks"])
    @session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, max_history_turns: 2)
  end

  def test_reply_adds_user_and_assistant_to_history
    assert_equal "hello there", @session.reply("hello")
    assert_equal [{ role: "user", content: "hello" }, { role: "assistant", content: "hello there" }], @session.history
  end

  def test_custom_answer_length_is_forwarded_to_generator
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, max_new_tokens: 3)

    session.reply("hello")

    assert_equal [3], @generator.requested_lengths
  end

  def test_response_size_returns_exactly_the_requested_number_of_words
    generator = StubGenerator.new(@tokenizer, ["hello, there how are you fine thanks"])
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: generator, response_size: 5)

    answer = session.reply("hello")

    assert_equal "hello there how are you", answer
    assert_equal 5, answer.split.length
  end

  def test_response_size_fails_explicitly_if_generation_is_too_short
    generator = StubGenerator.new(@tokenizer, ["hello"])
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: generator, response_size: 2)

    error = assert_raises(RuntimeError) { session.reply("hello") }

    assert_match(/ended before reaching the requested 2 words/, error.message)
  end

  def test_prompt_contains_prior_turns
    @session.reply("hello")
    @session.reply("how are you")
    prompt = @tokenizer.decode(@generator.prompts.last)
    assert_includes prompt, "hello"
    assert_includes prompt, "hello there"
    assert_includes prompt, "how are you"
  end

  def test_reset_each_message_uses_fresh_context
    session = NanoLLM::ChatSession.new(
      tokenizer: @tokenizer, generator: @generator, reset_each_message: true
    )
    session.reply("hello")
    session.reply("how are you")

    prompt = @tokenizer.decode(@generator.prompts.last)
    refute_includes prompt, "hello there"
    assert_includes prompt, "how are you"
    assert_equal [
      { role: "user", content: "how are you" },
      { role: "assistant", content: "i am fine" }
    ], session.history
  end

  def test_reset_clears_history
    @session.reply("hello")
    @session.reset
    assert_empty @session.history
  end

  def test_rejects_blank_message
    assert_raises(ArgumentError) { @session.reply("   ") }
    assert_empty @session.history
  end

  def test_limits_prompt_history_without_deleting_session_history
    @session.reply("hello")
    @session.reply("how are you")
    @session.reply("thanks")
    prompt = @tokenizer.decode(@generator.prompts.last)
    refute_includes prompt, "hello there"
    assert_equal 6, @session.history.length
  end
  def test_system_prompt_is_included_in_generated_context
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, system_prompt: "hello world")
    session.reply("hello")
    prompt = @tokenizer.decode(@generator.prompts.last)
    assert_includes prompt, "hello world"
  end

  def test_context_budget_trims_old_turns
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, max_new_tokens: 5, context_length: 24)
    session.reply("hello")
    session.reply("how are you")
    session.reply("thanks")
    prompt = @generator.prompts.last
    assert_operator prompt.length, :<=, 19
    assert_equal 6, session.history.length
  end

  def test_rejects_invalid_context_length
    assert_raises(ArgumentError) do
      NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, context_length: 0)
    end
  end

  def test_retrieved_answer_bypasses_generation_and_is_recorded
    dataset = NanoLLM::Dataset.new([
      {
        "id" => "soul",
        "messages" => [
          { "role" => "user", "content" => "What is the soul?" },
          { "role" => "assistant", "content" => "The soul is central to a person's life and reason." }
        ]
      }
    ])
    retriever = NanoLLM::AnswerRetriever.new(dataset: dataset)
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator, retriever: retriever)

    assert_equal "The soul is central to a person's life and reason.", session.reply("What is soul?")
    assert_empty @generator.prompts
    assert_equal "assistant", session.history.last[:role]
  end

  def test_unmatched_query_uses_configured_safe_fallback
    dataset = NanoLLM::Dataset.new([
      {
        "id" => "soul",
        "messages" => [
          { "role" => "user", "content" => "What is the soul?" },
          { "role" => "assistant", "content" => "The soul is central to a person's life and reason." }
        ]
      }
    ])
    retriever = NanoLLM::AnswerRetriever.new(dataset: dataset)
    session = NanoLLM::ChatSession.new(tokenizer: @tokenizer, generator: @generator,
      retriever: retriever, fallback_response: "Could you name a specific idea?")

    assert_equal "Could you name a specific idea?", session.reply("What does Plato think?")
    assert_empty @generator.prompts
  end

end
