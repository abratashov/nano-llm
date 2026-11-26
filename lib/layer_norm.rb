module NanoLLM
  class LayerNorm
    attr_reader :dim, :gamma, :beta

    def initialize(dim:, epsilon: 1e-5)
      raise ArgumentError, "dim must be positive" unless dim.is_a?(Integer) && dim.positive?
      raise ArgumentError, "epsilon must be positive" unless epsilon.is_a?(Numeric) && epsilon.positive? && epsilon.finite?

      @dim = dim
      @epsilon = epsilon.to_f
      @gamma = Array.new(dim, 1.0)
      @beta = Array.new(dim, 0.0)
    end

    # Normalizes each vector in a sequence independently.
    # Input and output shape: [sequence_length, dimension].
    def forward(inputs)
      validate_inputs!(inputs)
      inputs.map do |vector|
        normalized, = normalize(vector)
        normalized.each_with_index.map { |value, i| value * gamma[i] + beta[i] }
      end
    end

    # Returns input, scale (gamma), and shift (beta) gradients.
    # Parameter gradients are summed across sequence positions.
    def backward(inputs, output_gradient)
      validate_inputs!(inputs)
      unless output_gradient.is_a?(Array) && output_gradient.length == inputs.length &&
             output_gradient.all? { |row| row.is_a?(Array) && row.length == dim && row.all? { |v| v.is_a?(Numeric) && v.finite? } }
        raise ArgumentError, "output_gradient must match the input sequence shape"
      end

      input_gradient = []
      gamma_gradient = Array.new(dim, 0.0)
      beta_gradient = Array.new(dim, 0.0)

      inputs.each_with_index do |vector, row|
        normalized, inverse_std = normalize(vector)
        upstream = output_gradient[row]
        dim.times do |i|
          gamma_gradient[i] += upstream[i] * normalized[i]
          beta_gradient[i] += upstream[i]
        end

        scaled = upstream.each_with_index.map { |value, i| value * gamma[i] }
        mean_scaled = scaled.sum / dim.to_f
        mean_scaled_normalized = scaled.zip(normalized).sum { |a, b| a * b } / dim.to_f
        input_gradient << scaled.each_with_index.map do |value, i|
          inverse_std * (value - mean_scaled - normalized[i] * mean_scaled_normalized)
        end
      end

      { input_gradient: input_gradient, gamma_gradient: gamma_gradient, beta_gradient: beta_gradient }
    end

    private

    def validate_inputs!(inputs)
      unless inputs.is_a?(Array) && inputs.all? do |vector|
        vector.is_a?(Array) && vector.length == dim && vector.all? { |value| value.is_a?(Numeric) && value.finite? }
      end
        raise ArgumentError, "inputs must be an array of numeric vectors of dimension #{dim}"
      end
    end

    def normalize(vector)
      mean = vector.sum / dim.to_f
      variance = vector.sum { |value| (value - mean)**2 } / dim.to_f
      inverse_std = 1.0 / Math.sqrt(variance + @epsilon)
      [vector.map { |value| (value - mean) * inverse_std }, inverse_std]
    end
  end
end
