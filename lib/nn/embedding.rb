# frozen_string_literal: true

module NanoLLM
  class Embedding
    attr_reader :weights, :vocab_size, :embedding_dim

    def initialize(vocab_size:, embedding_dim:, seed: 42)
      validate_dimension(:vocab_size, vocab_size)
      validate_dimension(:embedding_dim, embedding_dim)

      @vocab_size = vocab_size
      @embedding_dim = embedding_dim
      random = Random.new(seed)
      limit = 1.0 / Math.sqrt(embedding_dim)

      @weights = Array.new(vocab_size) do
        Array.new(embedding_dim) { random.rand(-limit..limit) }
      end
    end

    def lookup(token_id)
      validate_token_id(token_id)
      @weights[token_id].dup
    end

    def forward(token_ids)
      raise ArgumentError, 'token_ids must be an enumerable' unless token_ids.respond_to?(:each)

      token_ids.map { |token_id| lookup(token_id) }
    end

    private

    def validate_dimension(name, value)
      return if value.is_a?(Integer) && value.positive?

      raise ArgumentError, "#{name} must be a positive integer"
    end

    def validate_token_id(token_id)
      return if token_id.is_a?(Integer) && token_id >= 0 && token_id < @vocab_size

      raise ArgumentError, "token ID must be in range 0...#{@vocab_size}"
    end
  end
end
