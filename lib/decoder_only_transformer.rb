require_relative "layer_norm"
require_relative "linear"

module NanoLLM
  class DecoderOnlyTransformer
    attr_reader :vocab_size, :embedding_dim, :blocks, :output_projection



    def initialize(vocab_size:, embedding_dim:, embedding:, positional_encoding:, blocks:, seed: 42)
      unless [vocab_size, embedding_dim].all? { |n| n.is_a?(Integer) && n.positive? }
        raise ArgumentError, "vocab_size and embedding_dim must be positive integers"
      end
      raise ArgumentError, "embedding must respond to lookup" unless embedding.respond_to?(:lookup)
      raise ArgumentError, "positional_encoding must respond to at" unless positional_encoding.respond_to?(:at)
      raise ArgumentError, "blocks must be a non-empty array of forward components" unless blocks.is_a?(Array) && !blocks.empty? && blocks.all? { |b| b.respond_to?(:forward) }

      @vocab_size = vocab_size
      @embedding_dim = embedding_dim
      @embedding = embedding
      @positional_encoding = positional_encoding
      @blocks = blocks
      @final_norm = LayerNorm.new(dim: embedding_dim)
      random = Random.new(seed)
      limit = Math.sqrt(6.0 / (embedding_dim + vocab_size))
      weights = Array.new(embedding_dim) { Array.new(vocab_size) { random.rand * 2 * limit - limit } }
      @output_projection = Linear.new(input_dim: embedding_dim, output_dim: vocab_size, weights: weights, bias: Array.new(vocab_size, 0.0))
      @last_hidden_states = nil
    end

    # Returns logits with shape [sequence_length, vocab_size].
    def forward(token_ids)
      validate_token_ids!(token_ids)
      vectors = token_ids.each_with_index.map do |id, position|
        token_vector = @embedding.lookup(id)
        position_vector = @positional_encoding.at(position)
        validate_vector!(token_vector, "embedding")
        validate_vector!(position_vector, "positional encoding")
        token_vector.each_with_index.map { |value, i| value + position_vector[i] }
      end

      @blocks.each do |block|
        vectors = block.forward(vectors)
        validate_sequence!(vectors, token_ids.length, "transformer block")
      end

      vectors = @final_norm.forward(vectors)
      @last_hidden_states = vectors.map(&:dup)
      @output_projection.forward(vectors)
    end

    # Backpropagates gradients through the vocabulary projection only.
    # Call forward(token_ids) first to cache the normalized hidden states.
    # Returns gradients for the projection parameters and hidden states.
    def backward(logit_gradient)
      raise ArgumentError, "forward must be called before backward" unless @last_hidden_states
      unless logit_gradient.is_a?(Array) && logit_gradient.length == @last_hidden_states.length &&
             logit_gradient.all? { |row| row.is_a?(Array) && row.length == @vocab_size && row.all? { |v| v.is_a?(Numeric) && v.finite? } }
        raise ArgumentError, "logit_gradient must have shape [sequence_length, #{@vocab_size}] and finite numeric values"
      end

      @output_projection.backward(@last_hidden_states, logit_gradient)
    end

    private

    def validate_token_ids!(ids)
      unless ids.is_a?(Array) && !ids.empty? && ids.all? { |id| id.is_a?(Integer) && id >= 0 && id < @vocab_size }
        raise ArgumentError, "token_ids must be a non-empty array of IDs within vocabulary range"
      end
    end

    def validate_vector!(vector, name)
      unless vector.is_a?(Array) && vector.length == @embedding_dim && vector.all? { |x| x.is_a?(Numeric) }
        raise ArgumentError, "#{name} must return a vector of dimension #{@embedding_dim}"
      end
    end

    def validate_sequence!(sequence, expected_length, name)
      unless sequence.is_a?(Array) && sequence.length == expected_length && sequence.all? { |row| row.is_a?(Array) && row.length == @embedding_dim && row.all? { |x| x.is_a?(Numeric) } }
        raise ArgumentError, "#{name} must return shape [#{expected_length}, #{@embedding_dim}]"
      end
    end
  end
end
