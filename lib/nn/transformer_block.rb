# frozen_string_literal: true

require_relative 'layer_norm'

module NanoLLM
  class TransformerBlock
    attr_reader :attention, :feed_forward, :norm1, :norm2

    def initialize(embedding_dim:, attention:, feed_forward:, epsilon: 1e-5)
      validate_components!(embedding_dim, attention, feed_forward)
      @embedding_dim = embedding_dim
      @attention = attention
      @feed_forward = feed_forward
      @norm1 = LayerNorm.new(dim: embedding_dim, epsilon: epsilon)
      @norm2 = LayerNorm.new(dim: embedding_dim, epsilon: epsilon)
    end

    def forward(inputs)
      validate_sequence!(inputs)
      normalized1 = @norm1.forward(inputs)
      @cache = { inputs: copy(inputs), normalized1: normalized1 }
      attended = run_component(@attention, normalized1, inputs.length, 'attention')
      residual1 = add(inputs, attended)
      @cache[:residual1] = residual1
      @cache[:normalized2] = @norm2.forward(residual1)
      transformed = run_component(@feed_forward, @cache[:normalized2], inputs.length, 'feed-forward')
      add(residual1, transformed)
    end

    # Propagates gradients through both residual branches and both pre-LayerNorms.
    def backward(inputs, output_gradient)
      validate_sequence!(inputs)
      validate_sequence!(output_gradient)
      validate_backward_state!(inputs)
      validate_backward_components!
      backward_gradients(inputs, output_gradient)
    end

    private

    def copy(value) = value.map(&:dup)

    def add(matrix_a, matrix_b)
      matrix_a.each_with_index.map do |row, row_index|
        row.each_with_index.map { |value, column_index| value + matrix_b[row_index][column_index] }
      end
    end

    def validate_components!(embedding_dim, attention, feed_forward)
      validate_embedding_dim!(embedding_dim)
      raise ArgumentError, 'attention must respond to forward' unless attention.respond_to?(:forward)
      raise ArgumentError, 'feed_forward must respond to forward' unless feed_forward.respond_to?(:forward)
    end

    def validate_embedding_dim!(embedding_dim)
      return if embedding_dim.is_a?(Integer) && embedding_dim.positive?

      raise ArgumentError, 'embedding_dim must be a positive integer'
    end

    def run_component(component, inputs, rows, name)
      output = component.forward(inputs)
      validate_output!(output, rows, name)
      output
    end

    def validate_backward_state!(inputs)
      return if @cache && @cache[:inputs] == inputs

      raise ArgumentError, 'backward requires a preceding forward call with the same inputs'
    end

    def validate_backward_components!
      validate_backward_component!(@feed_forward, 'feed_forward')
      validate_backward_component!(@attention, 'attention')
    end

    def validate_backward_component!(component, name)
      return if component.respond_to?(:backward)

      raise ArgumentError, "#{name} must respond to backward to use TransformerBlock#backward"
    end

    def backward_gradients(inputs, output_gradient)
      ffn, norm2 = feed_forward_gradients(output_gradient)
      residual1_gradient = add(output_gradient, norm2[:input_gradient])
      attention = @attention.backward(@cache[:normalized1], residual1_gradient)
      norm1 = @norm1.backward(inputs, attention[:input_gradient])
      parameter_gradients(attention, ffn, norm1, norm2, residual1_gradient)
    end

    def parameter_gradients(attention, ffn, norm1, norm2, residual1_gradient)
      {
        input_gradient: add(residual1_gradient, norm1[:input_gradient]),
        attention_gradients: attention,
        feed_forward_gradients: ffn,
        norm1_gradients: norm1.slice(:gamma_gradient, :beta_gradient),
        norm2_gradients: norm2.slice(:gamma_gradient, :beta_gradient)
      }
    end

    def feed_forward_gradients(output_gradient)
      ffn = @feed_forward.backward(@cache[:normalized2], output_gradient)
      norm2 = @norm2.backward(@cache[:residual1], ffn[:input_gradient])
      [ffn, norm2]
    end

    def validate_output!(value, rows, stage)
      return if valid_sequence_shape?(value, rows)

      raise ArgumentError,
            "#{stage} output must have shape [#{rows}, #{@embedding_dim}] with finite values"
    end

    def validate_sequence!(value)
      return if valid_sequence_shape?(value)

      raise ArgumentError, "sequence must contain finite vectors of dimension #{@embedding_dim}"
    end

    def valid_sequence_shape?(sequence, length = nil)
      return false unless sequence.is_a?(Array)
      return false if length ? sequence.length != length : sequence.empty?

      sequence.all? { |row| valid_vector?(row) }
    end

    def valid_vector?(vector)
      vector.is_a?(Array) && vector.length == @embedding_dim &&
        vector.all? { |value| value.is_a?(Numeric) && value.finite? }
    end
  end
end
