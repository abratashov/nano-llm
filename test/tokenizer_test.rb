require "minitest/autorun"
require "tmpdir"
require_relative "../lib/tokenizer"

class TokenizerTest < Minitest::Test
  def setup
    @tokenizer = NanoLLM::Tokenizer.new.build(["Hello, world! Cats don't fly.", "Hello cats."])
  end

  def test_special_tokens_are_first_and_reserved
    assert_equal NanoLLM::Tokenizer::SPECIAL_TOKENS, @tokenizer.vocabulary.first(7)
  end

  def test_tokenize_lowercases_and_separates_punctuation
    assert_equal ["hello", ",", "world", "!", "cats", "don't", "fly", "."],
      @tokenizer.tokenize("Hello, world! Cats don't fly.")
  end

  def test_encode_returns_ids
    ids = @tokenizer.encode("hello cats")
    assert_equal 2, ids.length
    assert ids.all? { |id| id.is_a?(Integer) }
  end

  def test_unknown_tokens_map_to_unk
    assert_equal [@tokenizer.token_to_id["<UNK>"]], @tokenizer.encode("unseenword")
  end

  def test_decode_round_trip_text
    ids = @tokenizer.encode("Hello, world!")
    assert_equal "hello, world!", @tokenizer.decode(ids)
  end

  def test_decode_can_skip_special_tokens
    ids = [@tokenizer.token_to_id["<BOS>"]] + @tokenizer.encode("hello")
    assert_equal "hello", @tokenizer.decode(ids, skip_special_tokens: true)
  end

  def test_save_and_load
    Dir.mktmpdir do |dir|
      path = File.join(dir, "tokenizer.json")
      @tokenizer.save(path)
      loaded = NanoLLM::Tokenizer.load(path)
      assert_equal @tokenizer.vocabulary, loaded.vocabulary
      assert_equal @tokenizer.encode("hello cats"), loaded.encode("hello cats")
    end
  end

  def test_special_tokens_are_preserved_by_tokenize_and_encode
    tokens = @tokenizer.tokenize("<BOS> <USER> Hello <SEP>")
    assert_equal ["<BOS>", "<USER>", "hello", "<SEP>"], tokens
    ids = @tokenizer.encode("<BOS> <USER> Hello <SEP>")
    assert_equal [0, 1, @tokenizer.token_to_id["hello"], 3], ids
  end

  def test_rejects_duplicate_vocabulary
    assert_raises(ArgumentError) do
      NanoLLM::Tokenizer.new(NanoLLM::Tokenizer::SPECIAL_TOKENS + ["foo", "foo"])
    end
  end

  def test_rejects_missing_special_tokens
    assert_raises(ArgumentError) { NanoLLM::Tokenizer.new(["hello"]) }
  end

  def test_rejects_invalid_text_input
    assert_raises(ArgumentError) { @tokenizer.tokenize(nil) }
  end
end
