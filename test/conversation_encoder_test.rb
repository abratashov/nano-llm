require "minitest/autorun"
require_relative "../lib/tokenizer"
require_relative "../lib/dataset"
require_relative "../lib/conversation_encoder"

class ConversationEncoderTest < Minitest::Test
  def setup
    @tokenizer = NanoLLM::Tokenizer.new.build(["Hello there", "Hi friend"])
    @encoder = NanoLLM::ConversationEncoder.new(tokenizer: @tokenizer)
  end

  def test_encodes_roles_and_end_markers
    ids = @encoder.encode([{ role: "user", content: "Hello there" }, { role: "assistant", content: "Hi friend" }])
    assert_equal @tokenizer.token_to_id["<BOS>"], ids.first
    assert_equal @tokenizer.token_to_id["<EOS>"], ids.last
    assert_includes ids, @tokenizer.token_to_id["<USER>"]
    assert_includes ids, @tokenizer.token_to_id["<ASSISTANT>"]
    assert_equal 2, ids.count(@tokenizer.token_to_id["<SEP>"])
  end

  def test_rejects_unknown_role
    assert_raises(ArgumentError) { @encoder.encode([{ role: "system", content: "Hello" }]) }
  end
end
