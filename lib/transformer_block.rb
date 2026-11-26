require_relative "layer_norm"

module NanoLLM
  class TransformerBlock
    attr_reader :attention, :feed_forward, :norm1, :norm2

    def initialize(embedding_dim:, attention:, feed_forward:, epsilon: 1e-5)
      raise ArgumentError, "embedding_dim must be a positive integer" unless embedding_dim.is_a?(Integer) && embedding_dim.positive?
      raise ArgumentError, "attention must respond to forward" unless attention.respond_to?(:forward)
      raise ArgumentError, "feed_forward must respond to forward" unless feed_forward.respond_to?(:forward)
      @embedding_dim, @attention, @feed_forward = embedding_dim, attention, feed_forward
      @norm1 = LayerNorm.new(dim: embedding_dim, epsilon: epsilon)
      @norm2 = LayerNorm.new(dim: embedding_dim, epsilon: epsilon)
    end

    def forward(inputs)
      validate_sequence!(inputs)
      @cache = { inputs: copy(inputs), normalized1: @norm1.forward(inputs) }
      attended = @attention.forward(@cache[:normalized1])
      validate_output!(attended, inputs.length, "attention")
      residual1 = add(inputs, attended)
      @cache[:residual1] = residual1
      @cache[:normalized2] = @norm2.forward(residual1)
      transformed = @feed_forward.forward(@cache[:normalized2])
      validate_output!(transformed, inputs.length, "feed-forward")
      add(residual1, transformed)
    end

    # Propagates gradients through both residual branches and both pre-LayerNorms.
    def backward(inputs, output_gradient)
      validate_sequence!(inputs)
      validate_sequence!(output_gradient)
      unless @cache && @cache[:inputs] == inputs
        raise ArgumentError, "backward requires a preceding forward call with the same inputs"
      end

      unless @feed_forward.respond_to?(:backward)
        raise ArgumentError, "feed_forward must respond to backward to use TransformerBlock#backward"
      end
      unless @attention.respond_to?(:backward)
        raise ArgumentError, "attention must respond to backward to use TransformerBlock#backward"
      end

      ffn = @feed_forward.backward(@cache[:normalized2], output_gradient)
      norm2 = @norm2.backward(@cache[:residual1], ffn[:input_gradient])
      residual1_gradient = add(output_gradient, norm2[:input_gradient])
      attention = @attention.backward(@cache[:normalized1], residual1_gradient)
      norm1 = @norm1.backward(inputs, attention[:input_gradient])
      {
        input_gradient: add(residual1_gradient, norm1[:input_gradient]),
        attention_gradients: attention,
        feed_forward_gradients: ffn,
        norm1_gradients: norm1.slice(:gamma_gradient, :beta_gradient),
        norm2_gradients: norm2.slice(:gamma_gradient, :beta_gradient)
      }
    end

    private
    def copy(value) = value.map(&:dup)
    def add(a, b) = a.each_with_index.map { |row, i| row.each_with_index.map { |v, j| v + b[i][j] } }
    def validate_output!(value, rows, stage)
      valid = value.is_a?(Array) && value.length == rows && value.all? { |row| row.is_a?(Array) && row.length == @embedding_dim && row.all? { |v| v.is_a?(Numeric) && v.finite? } }
      raise ArgumentError, "#{stage} output must have shape [#{rows}, #{@embedding_dim}] with finite values" unless valid
    end

    def validate_sequence!(value)
      valid = value.is_a?(Array) && !value.empty? && value.all? { |row| row.is_a?(Array) && row.length == @embedding_dim && row.all? { |v| v.is_a?(Numeric) && v.finite? } }
      raise ArgumentError, "sequence must contain finite vectors of dimension #{@embedding_dim}" unless valid
    end
  end
end
