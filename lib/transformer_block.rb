require_relative "layer_norm"

module NanoLLM
  class TransformerBlock
    def initialize(embedding_dim:, attention:, feed_forward:, epsilon: 1e-5)
      raise ArgumentError, "embedding_dim must be a positive integer" unless embedding_dim.is_a?(Integer) && embedding_dim.positive?
      raise ArgumentError, "attention must respond to forward" unless attention.respond_to?(:forward)
      raise ArgumentError, "feed_forward must respond to forward" unless feed_forward.respond_to?(:forward)

      @embedding_dim = embedding_dim
      @attention = attention
      @feed_forward = feed_forward
      @norm1 = LayerNorm.new(dim: embedding_dim, epsilon: epsilon)
      @norm2 = LayerNorm.new(dim: embedding_dim, epsilon: epsilon)
    end

    def forward(inputs)
      validate_inputs(inputs)
      normalized = @norm1.forward(inputs)
      attended = @attention.forward(normalized)
      validate_output(attended, inputs.length, "attention")
      residual = add(inputs, attended)

      normalized = @norm2.forward(residual)
      transformed = @feed_forward.forward(normalized)
      validate_output(transformed, inputs.length, "feed-forward")
      add(residual, transformed)
    end

    private

    def add(left, right)
      left.each_with_index.map { |row, i| row.each_with_index.map { |value, j| value + right[i][j] } }
    end

    def validate_inputs(inputs)
      unless inputs.is_a?(Array) && inputs.all? { |row| row.is_a?(Array) && row.length == @embedding_dim && row.all? { |x| x.is_a?(Numeric) } }
        raise ArgumentError, "inputs must be an array of vectors with dimension #{@embedding_dim}"
      end
    end

    def validate_output(output, rows, stage)
      unless output.is_a?(Array) && output.length == rows && output.all? { |row| row.is_a?(Array) && row.length == @embedding_dim && row.all? { |x| x.is_a?(Numeric) } }
        raise ArgumentError, "#{stage} output must have shape [#{rows}, #{@embedding_dim}]"
      end
    end
  end
end
