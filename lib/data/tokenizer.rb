# frozen_string_literal: true

require 'json'

module NanoLLM
  module TokenizerBuildOperations
    private

    def pretokenize(text)
      text.scan(Tokenizer::TOKEN_PATTERN).map do |token|
        Tokenizer::SPECIAL_TOKENS.include?(token) ? token : token.downcase
      end
    end

    def validate_texts!(texts)
      texts.each { |text| raise ArgumentError, 'each text must be a String' unless text.is_a?(String) }
    end

    def build_word_vocabulary(texts, min_frequency, max_vocab_size)
      frequencies = word_frequencies(texts)
      @merges = []
      assign_vocabulary(word_vocabulary(frequencies, min_frequency, max_vocab_size))
      @statistics = statistics_for(texts, frequencies)
    end

    def word_frequencies(texts)
      frequencies = Hash.new(0)
      texts.each do |text|
        tokenize(text).each { |token| frequencies[token] += 1 unless Tokenizer::SPECIAL_TOKENS.include?(token) }
      end
      frequencies
    end

    def word_vocabulary(frequencies, min_frequency, max_vocab_size)
      tokens = frequencies.select { |_token, count| count >= min_frequency }
                          .sort_by { |token, count| [-count, token] }
                          .map(&:first)
      tokens = tokens.take(max_vocab_size - Tokenizer::SPECIAL_TOKENS.length) if max_vocab_size
      Tokenizer::SPECIAL_TOKENS + tokens
    end

    def build_bpe_vocabulary(texts, min_frequency, max_vocab_size)
      sequences = bpe_training_sequences(texts)
      vocabulary = initial_bpe_vocabulary(sequences, max_vocab_size)
      sequences.map! { |sequence| sequence.map { |symbol| vocabulary.include?(symbol) ? symbol : '<UNK>' } }
      train_bpe_merges!(sequences, vocabulary, min_frequency, max_vocab_size)
      assign_vocabulary(vocabulary)
      @statistics = bpe_statistics(texts)
    end

    def bpe_training_sequences(texts)
      texts.flat_map do |text|
        pretokenize(text).filter_map do |token|
          next if Tokenizer::SPECIAL_TOKENS.include?(token)

          bpe_word?(token) ? [Tokenizer::WORD_START, *token.chars] : [token]
        end
      end
    end

    def initial_bpe_vocabulary(sequences, max_vocab_size)
      frequencies = Hash.new(0)
      sequences.each { |sequence| sequence.each { |symbol| frequencies[symbol] += 1 } }
      symbols = frequencies.keys.sort_by { |symbol| [-frequencies[symbol], symbol] }
      symbols = symbols.take(max_vocab_size - Tokenizer::SPECIAL_TOKENS.length) if max_vocab_size
      Tokenizer::SPECIAL_TOKENS + symbols
    end

    def train_bpe_merges!(sequences, vocabulary, min_frequency, max_vocab_size)
      while !max_vocab_size || vocabulary.length < max_vocab_size
        candidate, count = most_frequent_pair(sequences)
        break unless candidate && count >= min_frequency

        merge_bpe_pair!(sequences, vocabulary, candidate)
      end
    end

    def most_frequent_pair(sequences)
      frequencies = Hash.new(0)
      sequences.each do |sequence|
        sequence.each_cons(2) do |left, right|
          frequencies[[left, right]] += 1 unless [left, right].include?('<UNK>')
        end
      end
      frequencies.max_by { |pair, frequency| [frequency, pair[0], pair[1]] }
    end

    def merge_bpe_pair!(sequences, vocabulary, pair)
      left, right = pair
      merged = left + right
      @merges << [left, right]
      vocabulary << merged unless vocabulary.include?(merged)
      sequences.map! { |sequence| merge_pair(sequence, left, right, merged) }
    end

    def bpe_statistics(texts)
      lengths = sequence_lengths(texts)
      unknown_token_statistics(texts).merge(
        unique_tokens: pretokenize(texts.join(' ')).uniq.length,
        vocabulary_size: @vocabulary.size,
        retained_tokens: [@vocabulary.size - Tokenizer::SPECIAL_TOKENS.size, 0].max,
        **sequence_length_statistics(lengths)
      ).freeze
    end

    def sequence_length_statistics(lengths)
      {
        min_sequence_length: lengths.min || 0,
        max_sequence_length: lengths.max || 0,
        average_sequence_length: lengths.empty? ? 0.0 : lengths.sum.to_f / lengths.length
      }
    end

    def sequence_lengths(texts)
      texts.map { |text| tokenize(text).length }
    end

    def average_sequence_length(texts)
      return 0.0 if texts.empty?

      texts.sum { |text| tokenize(text).length }.to_f / texts.length
    end
  end

  module TokenizerBPEOperations
    def tokenize(text)
      raise ArgumentError, 'text must be a String' unless text.is_a?(String)
      return pretokenize(text) if @algorithm == :word

      pretokenize(text).flat_map { |token| tokenize_bpe_token(token) }
    end

    private

    def bpe_word?(token)
      Tokenizer::WORD_PATTERN.match?(token) || Tokenizer::NUMBER_PATTERN.match?(token)
    end

    def tokenize_bpe_token(token)
      return [token] if Tokenizer::SPECIAL_TOKENS.include?(token)
      return apply_merges([Tokenizer::WORD_START, *token.chars]) if bpe_word?(token)

      [@token_to_id.key?(token) ? token : '<UNK>']
    end

    def apply_merges(symbols)
      @merges.each do |left, right|
        symbols = merge_pair(symbols, left, right, left + right)
      end
      symbols.map { |symbol| @token_to_id.key?(symbol) ? symbol : '<UNK>' }
    end

    def merge_pair(sequence, left, right, merged)
      output = []
      index = 0
      merge = { left: left, right: right, merged: merged }
      index = append_merged_or_original(sequence, output, index, merge) while index < sequence.length
      output
    end

    def append_merged_or_original(sequence, output, index, merge)
      if sequence[index] == merge[:left] && sequence[index + 1] == merge[:right]
        output << merge[:merged]
        index + 2
      else
        output << sequence[index]
        index + 1
      end
    end

    def detokenize_bpe(tokens)
      text = tokens.each_with_object(String.new) do |token, output|
        append_bpe_token(output, token)
      end
      detokenize(text.split)
    end

    def append_bpe_token(output, token)
      if token.start_with?(Tokenizer::WORD_START)
        append_word_start(output, token)
      elsif token.match?(/\A[\p{L}\p{M}\d]/u)
        output << token
      else
        append_spaced_token(output, token)
      end
    end

    def append_spaced_token(output, token)
      output << ' ' unless output.empty? || output.end_with?(' ')
      output << token
      output << ' ' if Tokenizer::SPECIAL_TOKENS.include?(token)
    end

    def append_word_start(output, token)
      output << ' ' unless output.empty? || output.end_with?(' ')
      output << token.delete_prefix(Tokenizer::WORD_START)
    end

    def detokenize(tokens)
      text = tokens.join(' ')
      text.gsub(/\s+([,.!?;:])/, '\\1')
          .gsub(/\s+([)\]}])/, '\\1')
          .gsub(/(\(|\[|\{)\s+/, '\\1')
          .gsub(/\s+(['’])/, '\\1')
    end
  end

  module TokenizerStatistics
    def unknown_token_statistics(texts)
      raise ArgumentError, 'texts must be an enumerable of strings' unless texts.respond_to?(:each)

      tokens = texts.flat_map { |text| content_tokens(text) }
      unknown_count = tokens.count { |token| token == '<UNK>' }
      {
        token_count: tokens.length,
        unknown_token_count: unknown_count,
        unknown_token_rate: tokens.empty? ? 0.0 : unknown_count.to_f / tokens.length
      }
    end

    private

    def content_tokens(text)
      raise ArgumentError, 'each text must be a String' unless text.is_a?(String)

      tokenize(text)
        .map { |token| @token_to_id.key?(token) ? token : '<UNK>' }
        .reject { |token| Tokenizer::NON_CONTENT_SPECIAL_TOKENS.include?(token) }
    end

    def statistics_for(texts, frequencies)
      token_count = frequencies.values.sum
      unknown_count = token_count - covered_token_count(frequencies)
      lengths = texts.map { |text| tokenize(text).length }
      {
        **token_frequency_statistics(frequencies, token_count, unknown_count),
        **sequence_length_statistics(lengths)
      }.freeze
    end

    def token_frequency_statistics(frequencies, token_count, unknown_count)
      {
        token_count: token_count,
        unique_tokens: frequencies.size,
        vocabulary_size: @vocabulary.size,
        retained_tokens: [@vocabulary.size - Tokenizer::SPECIAL_TOKENS.size, 0].max,
        unknown_token_count: unknown_count,
        unknown_token_rate: token_count.zero? ? 0.0 : unknown_count.to_f / token_count
      }
    end

    def covered_token_count(frequencies)
      frequencies.sum { |token, count| @token_to_id.key?(token) ? count : 0 }
    end
  end

  module TokenizerVocabularyOperations
    private

    def assign_vocabulary(vocabulary)
      validate_vocabulary!(vocabulary)
      @vocabulary = vocabulary.dup
      @token_to_id = @vocabulary.each_with_index.to_h
    end

    def validate_vocabulary!(vocabulary)
      unless vocabulary.is_a?(Array) && vocabulary.all?(String)
        raise ArgumentError, 'vocabulary must be an array of strings'
      end
      raise ArgumentError, 'vocabulary contains duplicate tokens' unless vocabulary.uniq.length == vocabulary.length

      missing = Tokenizer::SPECIAL_TOKENS - vocabulary
      raise ArgumentError, "vocabulary missing special tokens: #{missing.join(', ')}" unless missing.empty?
    end

    def assign_algorithm(algorithm)
      @algorithm = algorithm
    end
  end

  module TokenizerPersistence
    def self.load(path)
      data = JSON.parse(File.read(path))
      validate_tokenizer_file!(data)
      return load_legacy_tokenizer(data) if data['format_version'].nil?

      load_current_tokenizer(data)
    rescue JSON::ParserError => e
      raise ArgumentError, "invalid tokenizer JSON: #{e.message}"
    end

    def self.validate_tokenizer_file!(data)
      raise ArgumentError, 'invalid tokenizer file: expected a JSON object' unless data.is_a?(Hash)
      raise ArgumentError, 'invalid tokenizer file: vocabulary missing' unless data['vocabulary'].is_a?(Array)
    end

    def self.load_legacy_tokenizer(data)
      tokenizer = Tokenizer.new(data['vocabulary'])
      tokenizer.send(:assign_algorithm, :word)
      tokenizer
    end

    def self.load_current_tokenizer(data)
      validate_format_version!(data['format_version'])
      algorithm = data['algorithm']
      raise ArgumentError, "invalid tokenizer file: unsupported algorithm #{algorithm.inspect}" unless
        %w[bpe word].include?(algorithm)

      merges = data['merges']
      validate_merges!(merges)
      tokenizer = Tokenizer.new(data['vocabulary'])
      tokenizer.send(:assign_algorithm, algorithm.to_sym)
      tokenizer.instance_variable_set(:@merges, merges.map(&:dup))
      tokenizer
    end

    def self.validate_format_version!(version)
      return if version == Tokenizer::FORMAT_VERSION

      raise ArgumentError,
            "unsupported tokenizer format version #{version.inspect}; rebuild this model with the current tokenizer"
    end

    def self.validate_merges!(merges)
      valid = merges.is_a?(Array) && merges.all? do |merge|
        merge.is_a?(Array) && merge.length == 2 && merge.all?(String)
      end
      raise ArgumentError, 'invalid tokenizer file: merges must be an array of token pairs' unless valid
    end
  end

  class Tokenizer
    SPECIAL_TOKENS = %w[<BOS> <USER> <ASSISTANT> <SEP> <EOS> <PAD> <UNK>].freeze
    NON_CONTENT_SPECIAL_TOKENS = (SPECIAL_TOKENS - ['<UNK>']).freeze
    TOKEN_PATTERN = /<[^>]+>|[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*|\d+(?:\.\d+)?|[^\s\p{L}\p{M}\d]/u
    WORD_PATTERN = /\A[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*\z/u
    NUMBER_PATTERN = /\A\d+(?:\.\d+)?\z/u
    WORD_START = '▁'
    FORMAT_VERSION = 2

    include TokenizerBuildOperations
    include TokenizerBPEOperations
    include TokenizerStatistics
    include TokenizerVocabularyOperations

    attr_reader :vocabulary, :token_to_id, :statistics, :merges, :algorithm

    def initialize(vocabulary = nil)
      @vocabulary = []
      @token_to_id = {}
      @statistics = {}
      @merges = []
      @algorithm = :word
      assign_vocabulary(vocabulary) if vocabulary
    end

    def build(texts, type: :word, min_frequency: 1, max_vocab_size: nil)
      texts = validate_build_options!(texts, type, min_frequency, max_vocab_size)
      @algorithm = type.to_s.to_sym
      if @algorithm == :word
        build_word_vocabulary(texts, min_frequency, max_vocab_size)
      else
        @merges = []
        build_bpe_vocabulary(texts, min_frequency, max_vocab_size)
      end
      self
    end

    def encode(text)
      raise ArgumentError, 'tokenizer vocabulary has not been built' if @token_to_id.empty?

      encode_tokens(tokenize(text))
    end

    def encode_tokens(tokens)
      raise ArgumentError, 'tokens must be an enumerable' unless tokens.respond_to?(:each)
      raise ArgumentError, 'tokenizer vocabulary has not been built' if @token_to_id.empty?

      tokens.map { |token| token_id(token) }
    end

    def decode(ids, skip_special_tokens: false)
      tokens = decoded_tokens(ids)
      tokens.reject! { |token| SPECIAL_TOKENS.include?(token) } if skip_special_tokens
      @algorithm == :bpe ? detokenize_bpe(tokens) : detokenize(tokens)
    end

    def save(path)
      raise ArgumentError, 'tokenizer vocabulary has not been built' if @vocabulary.empty?

      File.write(path, JSON.pretty_generate(serialized_data))
      path
    end

    def self.load(path)
      TokenizerPersistence.load(path)
    end

    private

    def validate_build_options!(texts, type, min_frequency, max_vocab_size)
      raise ArgumentError, 'texts must be an enumerable of strings' unless texts.respond_to?(:each)

      validate_min_frequency!(min_frequency)
      validate_max_vocab_size!(max_vocab_size)
      texts = texts.to_a
      validate_texts!(texts)
      validate_type!(type)
      texts
    end

    def validate_min_frequency!(min_frequency)
      return if min_frequency.is_a?(Integer) && min_frequency.positive?

      raise ArgumentError, 'min_frequency must be a positive integer'
    end

    def validate_type!(type)
      normalized_type = type.to_s
      return if %w[word bpe].include?(normalized_type)

      raise ArgumentError, "unsupported tokenizer type: #{normalized_type.inspect} (expected word or bpe)"
    end

    def validate_max_vocab_size!(size)
      return unless size && (!size.is_a?(Integer) || size < SPECIAL_TOKENS.length)

      raise ArgumentError, "max_vocab_size must be an integer >= #{SPECIAL_TOKENS.length}"
    end

    def token_id(token)
      raise ArgumentError, 'tokens must be strings' unless token.is_a?(String)

      @token_to_id.fetch(token, @token_to_id.fetch('<UNK>'))
    end

    def decoded_tokens(ids)
      raise ArgumentError, 'ids must be an enumerable' unless ids.respond_to?(:each)

      ids.map do |id|
        raise ArgumentError, 'token IDs must be integers' unless id.is_a?(Integer)

        @vocabulary.fetch(id) { raise ArgumentError, "unknown token ID: #{id}" }
      end
    end

    def serialized_data
      {
        format_version: FORMAT_VERSION,
        algorithm: @algorithm.to_s,
        special_tokens: SPECIAL_TOKENS,
        vocabulary: @vocabulary,
        merges: @merges
      }
    end
  end
end
