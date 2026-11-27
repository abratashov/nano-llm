require "minitest/autorun"
require "tmpdir"
require "json"
require_relative "../lib/tokenizer"

class TokenizerTest < Minitest::Test
  def test_build_limits_vocab_by_frequency_with_deterministic_ties
    tokenizer = NanoLLM::Tokenizer.new.build(["z z a a b"], max_vocab_size: 9)
    assert_equal NanoLLM::Tokenizer::SPECIAL_TOKENS + %w[a z], tokenizer.vocabulary
    assert_equal 5, tokenizer.statistics[:token_count]
    assert_equal 3, tokenizer.statistics[:unique_tokens]
    assert_equal 0.2, tokenizer.statistics[:unknown_token_rate]
  end

  def test_min_frequency_and_unknown_token_rate
    tokenizer = NanoLLM::Tokenizer.new.build(["apple apple pear"], min_frequency: 2)
    assert_includes tokenizer.vocabulary, "apple"
    refute_includes tokenizer.vocabulary, "pear"
    assert_equal 1.0 / 3, tokenizer.statistics[:unknown_token_rate]
  end

  def test_max_vocab_size_must_include_special_tokens
    assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.build(["text"], max_vocab_size: 6) }
  assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.build(["text"], max_vocab_size: 1.5) }
  assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.build(["text"], min_frequency: 0) }
  assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.build([1]) }
  assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.build(["text", nil]) }
  assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.tokenize(nil) }
end
end

class TokenizerStatsTest < Minitest::Test
  def test_save_load_preserves_vocabulary
    tokenizer = NanoLLM::Tokenizer.new.build(["hello world"])
    Dir.mktmpdir do |dir|
      path = File.join(dir, "tokenizer.json")
      tokenizer.save(path)
      loaded = NanoLLM::Tokenizer.load(path)
      assert_equal tokenizer.vocabulary, loaded.vocabulary
      assert_equal tokenizer.encode("hello"), loaded.encode("hello")
    end
  end
end
