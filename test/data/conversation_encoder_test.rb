# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/data/tokenizer'
require_relative '../../lib/data/dataset'
require_relative '../../lib/data/conversation_encoder'

class ConversationEncoderTest < Minitest::Test
  def setup
    @tokenizer = NanoLLM::Tokenizer.new.build(['Hello there', 'Hi friend'])
    @encoder = NanoLLM::ConversationEncoder.new(tokenizer: @tokenizer)
  end

  def test_encodes_roles_and_end_markers
    ids = @encoder.encode([{ role: 'user', content: 'Hello there' }, { role: 'assistant', content: 'Hi friend' }])
    assert_marker_ids(ids)
    assert_equal 2, ids.count(token_id('<SEP>'))
  end

  def assert_marker_ids(ids)
    assert_equal token_id('<BOS>'), ids.first
    assert_equal token_id('<EOS>'), ids.last
    assert_includes ids, token_id('<USER>')
    assert_includes ids, token_id('<ASSISTANT>')
  end

  def token_id(token)
    @tokenizer.token_to_id[token]
  end

  def test_rejects_unknown_role
    assert_raises(ArgumentError) { @encoder.encode([{ role: 'system', content: 'Hello' }]) }
  end
end

class ConversationEncoderInstructionMaskTest < Minitest::Test
  def setup
    @tokenizer = NanoLLM::Tokenizer.new.build(['question answer user assistant'])
    @encoder = NanoLLM::ConversationEncoder.new(tokenizer: @tokenizer)
  end

  def test_masks_user_tokens_and_marks_assistant_response
    ids, mask = encoded_instruction
    assert_equal ids.length, mask.length
    assert_response_mask(ids, mask)
    assert_equal true, mask.last
  end

  def encoded_instruction
    conversation = [{ role: 'user', content: 'question' }, { role: 'assistant', content: 'answer' }]
    result = @encoder.encode_with_target_mask(conversation)
    [result[:tokens], result[:target_mask]]
  end

  def assert_response_mask(ids, mask)
    assistant_id = @tokenizer.token_to_id['<ASSISTANT>']
    assert_equal false, mask[ids.index(@tokenizer.token_to_id['<USER>'])]
    assert_equal false, mask[ids.index(assistant_id)]
    answer_start = ids.index(assistant_id) + 1
    assert_equal Array.new(1, true), mask.slice(answer_start, 1)
  end
end
