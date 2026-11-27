require "minitest/autorun"
require_relative "../lib/tokenizer"
require_relative "../lib/chat_session"

class ChatSessionTest < Minitest::Test
  class StubGenerator
    attr_reader :prompts
    def initialize(tokenizer, replies)
      @tokenizer, @replies = tokenizer, replies
      @prompts = []
    end
    def generate(prompt:, max_new_tokens:, strategy:, eos_token_id:)
      @prompts << prompt.dup
      prompt + @tokenizer.encode(@replies.shift) + [eos_token_id]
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

  def test_prompt_contains_prior_turns
    @session.reply("hello")
    @session.reply("how are you")
    prompt = @tokenizer.decode(@generator.prompts.last)
    assert_includes prompt, "hello"
    assert_includes prompt, "hello there"
    assert_includes prompt, "how are you"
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

end
