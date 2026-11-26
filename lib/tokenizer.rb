require "json"

module NanoLLM
  class Tokenizer
    SPECIAL_TOKENS = %w[<BOS> <USER> <ASSISTANT> <SEP> <EOS> <PAD> <UNK>].freeze
    TOKEN_PATTERN = /<[^>]+>|[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*|\d+(?:\.\d+)?|[^\s\p{L}\p{M}\d]/u

    attr_reader :vocabulary, :token_to_id



    def initialize(vocabulary = nil)
      @vocabulary = []
      @token_to_id = {}
      set_vocabulary(vocabulary) if vocabulary
    end

    def build(texts, min_frequency: 1)
      raise ArgumentError, "texts must be an enumerable of strings" unless texts.respond_to?(:each)
      raise ArgumentError, "min_frequency must be a positive integer" unless min_frequency.is_a?(Integer) && min_frequency.positive?

      frequencies = Hash.new(0)
      texts.each do |text|
        raise ArgumentError, "each text must be a String" unless text.is_a?(String)
        tokenize(text).each do |token|
          frequencies[token] += 1 unless SPECIAL_TOKENS.include?(token)
        end
      end

      tokens = frequencies.select { |_token, count| count >= min_frequency }.keys.sort
      set_vocabulary(SPECIAL_TOKENS + tokens)
      self
    end

    def tokenize(text)
      raise ArgumentError, "text must be a String" unless text.is_a?(String)
      text.scan(TOKEN_PATTERN).map { |token| SPECIAL_TOKENS.include?(token) ? token : token.downcase }
    end

    def encode(text)
      raise ArgumentError, "tokenizer vocabulary has not been built" if @token_to_id.empty?
      tokenize(text).map { |token| @token_to_id.fetch(token, @token_to_id.fetch("<UNK>")) }
    end

    def decode(ids, skip_special_tokens: false)
      raise ArgumentError, "ids must be an enumerable" unless ids.respond_to?(:each)
      tokens = ids.map do |id|
        raise ArgumentError, "token IDs must be integers" unless id.is_a?(Integer)
        @vocabulary.fetch(id) { raise ArgumentError, "unknown token ID: #{id}" }
      end
      tokens.reject! { |token| SPECIAL_TOKENS.include?(token) } if skip_special_tokens
      detokenize(tokens)
    end

    def save(path)
      raise ArgumentError, "tokenizer vocabulary has not been built" if @vocabulary.empty?
      File.write(path, JSON.pretty_generate({ special_tokens: SPECIAL_TOKENS, vocabulary: @vocabulary }))
      path
    end

    def self.load(path)
      data = JSON.parse(File.read(path))
      raise ArgumentError, "invalid tokenizer file: vocabulary missing" unless data["vocabulary"].is_a?(Array)
      new(data["vocabulary"])
    end

    private

    def set_vocabulary(vocabulary)
      raise ArgumentError, "vocabulary must be an array of strings" unless vocabulary.is_a?(Array) && vocabulary.all? { |token| token.is_a?(String) }
      raise ArgumentError, "vocabulary contains duplicate tokens" unless vocabulary.uniq.length == vocabulary.length
      missing = SPECIAL_TOKENS - vocabulary
      raise ArgumentError, "vocabulary missing special tokens: #{missing.join(', ')}" unless missing.empty?
      @vocabulary = vocabulary.dup
      @token_to_id = @vocabulary.each_with_index.to_h
    end

    def detokenize(tokens)
      text = tokens.join(" ")
      text.gsub(/\s+([,.!?;:])/, '\\1')
           .gsub(/\s+([)\]}])/, '\\1')
           .gsub(/([(\[{])\s+/, '\\1')
           .gsub(/\s+(['’])/, '\\1')
    end
  end
end
