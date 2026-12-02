# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'json'
require_relative '../../lib/data/tokenizer'

class TokenizerTest < Minitest::Test
  def test_training_is_deterministic
    texts = ['banana bandana', 'banana']
    first = NanoLLM::Tokenizer.new.build(texts, type: :bpe)
    second = NanoLLM::Tokenizer.new.build(texts, type: :bpe)

    assert_equal first.vocabulary, second.vocabulary
    assert_equal first.merges, second.merges
  end

  def test_word_tokenizer_is_the_default
    tokenizer = NanoLLM::Tokenizer.new.build(['Hello, world!'])

    assert_equal :word, tokenizer.algorithm
    assert_empty tokenizer.merges
    assert_equal %w[hello , world !], tokenizer.tokenize('Hello, world!')
  end

  def test_unseen_word_uses_known_subword_pieces
    tokenizer = NanoLLM::Tokenizer.new.build(['cat cart cat cart'], type: :bpe)
    ids = tokenizer.encode('car')

    refute_includes ids, tokenizer.token_to_id['<UNK>']
    assert_equal 'car', tokenizer.decode(ids)
  end

  def test_special_tokens_are_atomic_and_punctuation_decodes_readably
    tokenizer = NanoLLM::Tokenizer.new.build(['hello, world!'], type: :bpe)
    ids = tokenizer.encode('<BOS> <USER> hello, world! <SEP> <EOS>')
    assert_special_tokens(tokenizer, ids)
    assert_equal 'hello, world!', tokenizer.decode(ids, skip_special_tokens: true)
  end

  def assert_special_tokens(tokenizer, ids)
    assert_special_token_ids(tokenizer, ids)
    assert_equal '<BOS> <USER> hello, world! <SEP> <EOS>', tokenizer.decode(ids)
  end

  def assert_special_token_ids(tokenizer, ids)
    assert_equal tokenizer.token_to_id['<BOS>'], ids.first
    assert_equal tokenizer.token_to_id['<USER>'], ids[1]
    assert_equal tokenizer.token_to_id['<SEP>'], ids[-2]
    assert_equal tokenizer.token_to_id['<EOS>'], ids.last
  end

  def test_validation_and_unknown_rate_statistics
    tokenizer = NanoLLM::Tokenizer.new.build(['apple apple'])
    stats = tokenizer.unknown_token_statistics(['apple z'])

    assert_operator stats[:unknown_token_rate], :>, 0.0
    assert_equal NanoLLM::Tokenizer::SPECIAL_TOKENS, tokenizer.vocabulary.first(7)
    assert_invalid_tokenizer_options
  end

  def assert_invalid_tokenizer_options
    assert_invalid_vocabulary_options
    assert_invalid_input_options
  end

  def assert_invalid_vocabulary_options
    assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.build(['text'], max_vocab_size: 6) }
    assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.build(['text'], max_vocab_size: 1.5) }
    assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.build(['text'], min_frequency: 0) }
  end

  def assert_invalid_input_options
    assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.build([1]) }
    assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.build(['text'], type: :character) }
    assert_raises(ArgumentError) { NanoLLM::Tokenizer.new.tokenize(nil) }
  end

  def test_split_statistics_do_not_change_trained_vocabulary_or_merges
    tokenizer = NanoLLM::Tokenizer.new.build(['training text'])
    vocabulary = tokenizer.vocabulary.dup
    merges = tokenizer.merges.map(&:dup)

    tokenizer.unknown_token_statistics(['validation-onlyword'])
    tokenizer.unknown_token_statistics(['test-onlyword'])

    assert_equal vocabulary, tokenizer.vocabulary
    assert_equal merges, tokenizer.merges
  end
end

class TokenizerArtifactTest < Minitest::Test
  def test_save_load_preserves_bpe_state_and_encoding
    tokenizer = NanoLLM::Tokenizer.new.build(['hello hello, world'], type: :bpe)
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'tokenizer.json')
      tokenizer.save(path)
      assert_bpe_artifact(tokenizer, NanoLLM::Tokenizer.load(path), path)
    end
  end

  def assert_bpe_artifact(tokenizer, loaded, path)
    assert_equal NanoLLM::Tokenizer::FORMAT_VERSION, JSON.parse(File.read(path))['format_version']
    assert_equal tokenizer.vocabulary, loaded.vocabulary
    assert_equal tokenizer.merges, loaded.merges
    assert_bpe_encoding(tokenizer, loaded)
  end

  def assert_bpe_encoding(tokenizer, loaded)
    text = 'hello, worlds!'
    assert_equal tokenizer.encode(text), loaded.encode(text)
    assert_equal tokenizer.decode(tokenizer.encode(text)), loaded.decode(loaded.encode(text))
  end

  def test_legacy_word_tokenizer_artifact_remains_loadable
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'legacy.json')
      File.write(path, JSON.generate(
                         special_tokens: NanoLLM::Tokenizer::SPECIAL_TOKENS,
                         vocabulary: NanoLLM::Tokenizer::SPECIAL_TOKENS + %w[hello world]
                       ))
      assert_legacy_word_tokenizer(NanoLLM::Tokenizer.load(path))
    end
  end

  def assert_legacy_word_tokenizer(tokenizer)
    assert_equal :word, tokenizer.algorithm
    assert_equal [tokenizer.token_to_id['hello']], tokenizer.encode('hello')
    assert_equal 'hello', tokenizer.decode(tokenizer.encode('hello'))
  end

  def test_unsupported_artifact_version_has_actionable_error
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'future.json')
      File.write(path, JSON.generate(format_version: 99, vocabulary: NanoLLM::Tokenizer::SPECIAL_TOKENS))
      error = assert_raises(ArgumentError) { NanoLLM::Tokenizer.load(path) }
      assert_match(/rebuild this model/, error.message)
    end
  end
end
