# frozen_string_literal: true

module NanoLLM
  class LayerNorm
    attr_reader :dim, :gamma, :beta

    def initialize(dim:, epsilon: 1e-5)
      raise ArgumentError, 'dim must be positive' unless dim.is_a?(Integer) && dim.positive?
      unless epsilon.is_a?(Numeric) && epsilon.positive? && epsilon.finite?
        raise ArgumentError,
              'epsilon must be positive'
      end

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
        normalized.each_with_index.map { |value, i| (value * gamma[i]) + beta[i] }
      end
    end

    # Returns input, scale (gamma), and shift (beta) gradients.
    # Parameter gradients are summed across sequence positions.
    def backward(inputs, output_gradient)
      validate_inputs!(inputs)
      validate_output_gradient!(output_gradient, inputs.length)
      gradients = empty_gradients
      inputs.each_with_index do |vector, row|
        gradients[:input_gradient] << backward_vector(vector, output_gradient[row], gradients)
      end
      gradients
    end

    private

    def validate_output_gradient!(gradient, sequence_length)
      valid = gradient.is_a?(Array) && gradient.length == sequence_length &&
              gradient.all? { |row| valid_gradient_vector?(row) }
      raise ArgumentError, 'output_gradient must match the input sequence shape' unless valid
    end

    def valid_gradient_vector?(row)
      row.is_a?(Array) && row.length == dim && row.all? { |value| value.is_a?(Numeric) && value.finite? }
    end

    def empty_gradients
      { input_gradient: [], gamma_gradient: Array.new(dim, 0.0), beta_gradient: Array.new(dim, 0.0) }
    end

    def backward_vector(vector, upstream, gradients)
      normalized, inverse_std = normalize(vector)
      accumulate_scale_shift_gradients(upstream, normalized, gradients)
      input_gradient(upstream, normalized, inverse_std)
    end

    def accumulate_scale_shift_gradients(upstream, normalized, gradients)
      dim.times do |index|
        gradients[:gamma_gradient][index] += upstream[index] * normalized[index]
        gradients[:beta_gradient][index] += upstream[index]
      end
    end

    def input_gradient(upstream, normalized, inverse_std)
      scaled = upstream.each_with_index.map { |value, index| value * gamma[index] }
      means = gradient_means(scaled, normalized)
      normalized_gradient(scaled, normalized, inverse_std, means)
    end

    def gradient_means(scaled, normalized)
      mean_scaled = scaled.sum / dim.to_f
      mean_scaled_normalized = scaled.zip(normalized).sum { |left, right| left * right } / dim.to_f
      [mean_scaled, mean_scaled_normalized]
    end

    def normalized_gradient(scaled, normalized, inverse_std, means)
      mean_scaled, mean_scaled_normalized = means
      scaled.each_with_index.map do |value, index|
        inverse_std * (value - mean_scaled - (normalized[index] * mean_scaled_normalized))
      end
    end

    def validate_inputs!(inputs)
      valid = inputs.is_a?(Array) && inputs.all? { |vector| valid_input_vector?(vector) }
      raise ArgumentError, "inputs must be an array of numeric vectors of dimension #{dim}" unless valid
    end

    def valid_input_vector?(vector)
      vector.is_a?(Array) && vector.length == dim &&
        vector.all? { |value| value.is_a?(Numeric) && value.finite? }
    end

    def normalize(vector)
      mean = vector.sum / dim.to_f
      variance = vector.sum { |value| (value - mean)**2 } / dim.to_f
      inverse_std = 1.0 / Math.sqrt(variance + @epsilon)
      [vector.map { |value| (value - mean) * inverse_std }, inverse_std]
    end
  end
end
