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

class ConversationEncoderInstructionMaskTest < Minitest::Test
  def setup
    @tokenizer = NanoLLM::Tokenizer.new.build(["question answer user assistant"])
    @encoder = NanoLLM::ConversationEncoder.new(tokenizer: @tokenizer)
  end

  def test_masks_user_tokens_and_marks_assistant_response
    conversation = [{ role: "user", content: "question" }, { role: "assistant", content: "answer" }]
    result = @encoder.encode_with_target_mask(conversation)
    ids = result[:tokens]
    mask = result[:target_mask]
    assert_equal ids.length, mask.length
    user_id = @tokenizer.token_to_id["<USER>"]
    assistant_id = @tokenizer.token_to_id["<ASSISTANT>"]
    assert_equal false, mask[ids.index(user_id)]
    assert_equal false, mask[ids.index(assistant_id)]
    answer_ids = @tokenizer.encode("answer")
    response_start = ids.index(assistant_id) + 1
    assert_equal Array.new(answer_ids.length, true), mask.slice(response_start, answer_ids.length)
    assert_equal true, mask.last # EOS target
  end
end
