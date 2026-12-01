require "json"

module NanoLLM
  class Tokenizer
    SPECIAL_TOKENS = %w[<BOS> <USER> <ASSISTANT> <SEP> <EOS> <PAD> <UNK>].freeze
    NON_CONTENT_SPECIAL_TOKENS = (SPECIAL_TOKENS - ["<UNK>"]).freeze
    TOKEN_PATTERN = /<[^>]+>|[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*|\d+(?:\.\d+)?|[^\s\p{L}\p{M}\d]/u
    WORD_PATTERN = /\A[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*\z/u
    NUMBER_PATTERN = /\A\d+(?:\.\d+)?\z/u
    WORD_START = "▁"
    FORMAT_VERSION = 2

    attr_reader :vocabulary, :token_to_id, :statistics, :merges, :algorithm

    def initialize(vocabulary = nil)
      @vocabulary = []
      @token_to_id = {}
      @statistics = {}
      @merges = []
      @algorithm = :word
      set_vocabulary(vocabulary) if vocabulary
    end

    def build(texts, type: :word, min_frequency: 1, max_vocab_size: nil)
      raise ArgumentError, "texts must be an enumerable of strings" unless texts.respond_to?(:each)
      raise ArgumentError, "min_frequency must be a positive integer" unless min_frequency.is_a?(Integer) && min_frequency.positive?
      if max_vocab_size && (!max_vocab_size.is_a?(Integer) || max_vocab_size < SPECIAL_TOKENS.length)
        raise ArgumentError, "max_vocab_size must be an integer >= #{SPECIAL_TOKENS.length}"
      end

      texts = texts.to_a
      texts.each { |text| raise ArgumentError, "each text must be a String" unless text.is_a?(String) }
      type = type.to_s
      unless %w[word bpe].include?(type)
        raise ArgumentError, "unsupported tokenizer type: #{type.inspect} (expected word or bpe)"
      end

      if type == "word"
        @algorithm = :word
        frequencies = Hash.new(0)
        texts.each do |text|
          tokenize(text).each { |token| frequencies[token] += 1 unless SPECIAL_TOKENS.include?(token) }
        end
        tokens = frequencies.select { |_token, count| count >= min_frequency }
                            .sort_by { |token, count| [-count, token] }
                            .map(&:first)
        tokens = tokens.take(max_vocab_size - SPECIAL_TOKENS.length) if max_vocab_size
        @merges = []
        set_vocabulary(SPECIAL_TOKENS + tokens)
        @statistics = statistics_for(texts, frequencies)
        return self
      end

      @algorithm = :bpe

      sequences = texts.flat_map do |text|
        pretokenize(text).filter_map do |token|
          next if SPECIAL_TOKENS.include?(token)
          if bpe_word?(token)
            [WORD_START, *token.chars]
          else
            [token]
          end
        end
      end

      base_frequencies = Hash.new(0)
      sequences.each { |sequence| sequence.each { |symbol| base_frequencies[symbol] += 1 } }
      base_symbols = base_frequencies.keys.sort_by { |symbol| [-base_frequencies[symbol], symbol] }
      if max_vocab_size
        base_symbols = base_symbols.take(max_vocab_size - SPECIAL_TOKENS.length)
      end

      vocabulary = SPECIAL_TOKENS + base_symbols
      @merges = []
      sequences.map! do |sequence|
        sequence.map { |symbol| vocabulary.include?(symbol) ? symbol : "<UNK>" }
      end

      while !max_vocab_size || vocabulary.length < max_vocab_size
        pair_frequencies = Hash.new(0)
        sequences.each do |sequence|
          sequence.each_cons(2) do |left, right|
            pair_frequencies[[left, right]] += 1 unless left == "<UNK>" || right == "<UNK>"
          end
        end
        candidate, count = pair_frequencies.max_by { |pair, frequency| [frequency, pair[0], pair[1]] }
        break unless candidate && count >= min_frequency

        left, right = candidate
        merged = left + right
        @merges << [left, right]
        vocabulary << merged unless vocabulary.include?(merged)
        sequences.map! { |sequence| merge_pair(sequence, left, right, merged) }
      end

      set_vocabulary(vocabulary)
      @statistics = unknown_token_statistics(texts).merge(
        unique_tokens: pretokenize(texts.join(" ")).uniq.length,
        vocabulary_size: @vocabulary.size,
        retained_tokens: [@vocabulary.size - SPECIAL_TOKENS.size, 0].max,
        min_sequence_length: texts.map { |text| tokenize(text).length }.min || 0,
        max_sequence_length: texts.map { |text| tokenize(text).length }.max || 0,
        average_sequence_length: texts.empty? ? 0.0 :
          texts.sum { |text| tokenize(text).length }.to_f / texts.length
      ).freeze
      self
    end

    def tokenize(text)
      raise ArgumentError, "text must be a String" unless text.is_a?(String)
      return pretokenize(text) if @algorithm == :word

      pretokenize(text).flat_map do |token|
        if SPECIAL_TOKENS.include?(token)
          [token]
        elsif bpe_word?(token)
          apply_merges([WORD_START, *token.chars])
        else
          [@token_to_id.key?(token) ? token : "<UNK>"]
        end
      end
    end

    def encode(text)
      raise ArgumentError, "tokenizer vocabulary has not been built" if @token_to_id.empty?
      encode_tokens(tokenize(text))
    end

    def encode_tokens(tokens)
      raise ArgumentError, "tokens must be an enumerable" unless tokens.respond_to?(:each)
      raise ArgumentError, "tokenizer vocabulary has not been built" if @token_to_id.empty?
      tokens.map do |token|
        raise ArgumentError, "tokens must be strings" unless token.is_a?(String)
        @token_to_id.fetch(token, @token_to_id.fetch("<UNK>"))
      end
    end

    def decode(ids, skip_special_tokens: false)
      raise ArgumentError, "ids must be an enumerable" unless ids.respond_to?(:each)
      tokens = ids.map do |id|
        raise ArgumentError, "token IDs must be integers" unless id.is_a?(Integer)
        @vocabulary.fetch(id) { raise ArgumentError, "unknown token ID: #{id}" }
      end
      tokens.reject! { |token| SPECIAL_TOKENS.include?(token) } if skip_special_tokens
      @algorithm == :bpe ? detokenize_bpe(tokens) : detokenize(tokens)
    end

    def unknown_token_statistics(texts)
      raise ArgumentError, "texts must be an enumerable of strings" unless texts.respond_to?(:each)
      tokens = texts.flat_map do |text|
        raise ArgumentError, "each text must be a String" unless text.is_a?(String)
        tokenize(text)
          .map { |token| @token_to_id.key?(token) ? token : "<UNK>" }
          .reject { |token| NON_CONTENT_SPECIAL_TOKENS.include?(token) }
      end
      unknown_count = tokens.count { |token| token == "<UNK>" }
      { token_count: tokens.length, unknown_token_count: unknown_count,
        unknown_token_rate: tokens.empty? ? 0.0 : unknown_count.to_f / tokens.length }
    end

    def save(path)
      raise ArgumentError, "tokenizer vocabulary has not been built" if @vocabulary.empty?
      File.write(path, JSON.pretty_generate({
        format_version: FORMAT_VERSION,
        algorithm: @algorithm.to_s,
        special_tokens: SPECIAL_TOKENS,
        vocabulary: @vocabulary,
        merges: @merges
      }))
      path
    end

    def self.load(path)
      data = JSON.parse(File.read(path))
      raise ArgumentError, "invalid tokenizer file: expected a JSON object" unless data.is_a?(Hash)
      unless data["vocabulary"].is_a?(Array)
        raise ArgumentError, "invalid tokenizer file: vocabulary missing"
      end

      version = data["format_version"]
      if version.nil?
        tokenizer = new(data["vocabulary"])
        tokenizer.send(:set_algorithm, :word)
        return tokenizer
      end
      unless version == FORMAT_VERSION
        raise ArgumentError,
          "unsupported tokenizer format version #{version.inspect}; rebuild this model with the current tokenizer"
      end

      algorithm = data["algorithm"]
      unless %w[bpe word].include?(algorithm)
        raise ArgumentError, "invalid tokenizer file: unsupported algorithm #{algorithm.inspect}"
      end
      merges = data["merges"]
      unless merges.is_a?(Array) && merges.all? { |merge| merge.is_a?(Array) && merge.length == 2 && merge.all? { |part| part.is_a?(String) } }
        raise ArgumentError, "invalid tokenizer file: merges must be an array of token pairs"
      end

      tokenizer = new(data["vocabulary"])
      tokenizer.send(:set_algorithm, algorithm.to_sym)
      tokenizer.instance_variable_set(:@merges, merges.map(&:dup))
      tokenizer
    rescue JSON::ParserError => error
      raise ArgumentError, "invalid tokenizer JSON: #{error.message}"
    end

    private

    def pretokenize(text)
      text.scan(TOKEN_PATTERN).map { |token| SPECIAL_TOKENS.include?(token) ? token : token.downcase }
    end

    def bpe_word?(token)
      WORD_PATTERN.match?(token) || NUMBER_PATTERN.match?(token)
    end

    def apply_merges(symbols)
      @merges.each do |left, right|
        merged = left + right
        symbols = merge_pair(symbols, left, right, merged)
      end
      symbols.map { |symbol| @token_to_id.key?(symbol) ? symbol : "<UNK>" }
    end

    def merge_pair(sequence, left, right, merged)
      output = []
      index = 0
      while index < sequence.length
        if sequence[index] == left && sequence[index + 1] == right
          output << merged
          index += 2
        else
          output << sequence[index]
          index += 1
        end
      end
      output
    end

    def set_vocabulary(vocabulary)
      raise ArgumentError, "vocabulary must be an array of strings" unless vocabulary.is_a?(Array) && vocabulary.all? { |token| token.is_a?(String) }
      raise ArgumentError, "vocabulary contains duplicate tokens" unless vocabulary.uniq.length == vocabulary.length
      missing = SPECIAL_TOKENS - vocabulary
      raise ArgumentError, "vocabulary missing special tokens: #{missing.join(', ')}" unless missing.empty?
      @vocabulary = vocabulary.dup
      @token_to_id = @vocabulary.each_with_index.to_h
    end

    def set_algorithm(algorithm)
      @algorithm = algorithm
    end

    def statistics_for(texts, frequencies)
      token_count = frequencies.values.sum
      covered = frequencies.sum { |token, count| @token_to_id.key?(token) ? count : 0 }
      lengths = texts.map { |text| tokenize(text).length }
      { token_count: token_count, unique_tokens: frequencies.size, vocabulary_size: @vocabulary.size,
        retained_tokens: [@vocabulary.size - SPECIAL_TOKENS.size, 0].max,
        unknown_token_count: token_count - covered, unknown_token_rate: token_count.zero? ? 0.0 : (token_count - covered).to_f / token_count,
        min_sequence_length: lengths.min || 0, max_sequence_length: lengths.max || 0,
        average_sequence_length: lengths.empty? ? 0.0 : lengths.sum.to_f / lengths.size }.freeze
    end

    def detokenize_bpe(tokens)
      text = tokens.each_with_object(String.new) do |token, output|
        if SPECIAL_TOKENS.include?(token)
          output << " " unless output.empty? || output.end_with?(" ")
          output << token << " "
        elsif token.start_with?(WORD_START)
          output << " " unless output.empty? || output.end_with?(" ")
          output << token.delete_prefix(WORD_START)
        elsif token.match?(/\A[\p{L}\p{M}\d]/u)
          output << token
        else
          output << " " unless output.empty? || output.end_with?(" ")
          output << token
        end
      end
      detokenize(text.split)
    end

    def detokenize(tokens)
      text = tokens.join(" ")
      text.gsub(/\s+([,.!?;:])/, '\\1')
           .gsub(/\s+([)\]}])/, '\\1')
           .gsub(/(\(|\[|\{)\s+/, '\\1')
           .gsub(/\s+(['’])/, '\\1')
    end
  end
end
