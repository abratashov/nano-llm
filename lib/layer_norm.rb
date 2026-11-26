module NanoLLM
  class LayerNorm
    def initialize(dim:, epsilon: 1e-5)
      raise ArgumentError, "dim must be positive" unless dim.is_a?(Integer) && dim.positive?
      raise ArgumentError, "epsilon must be positive" unless epsilon.is_a?(Numeric) && epsilon.positive?

      @dim = dim
      @epsilon = epsilon
      @gamma = Array.new(dim, 1.0)
      @beta = Array.new(dim, 0.0)
    end

    # Normalizes each vector in a sequence independently.
    # Input and output shape: [sequence_length, dimension].
    def forward(inputs)
      unless inputs.is_a?(Array)
        raise ArgumentError, "inputs must be an array of vectors"
      end

      inputs.map do |vector|
        unless vector.is_a?(Array) && vector.length == @dim && vector.all? { |value| value.is_a?(Numeric) }
          raise ArgumentError, "Expected a numeric vector of dimension #{@dim}"
        end

        mean = vector.sum / @dim.to_f
        variance = vector.sum { |value| (value - mean)**2 } / @dim
        denominator = Math.sqrt(variance + @epsilon)

        vector.each_with_index.map do |value, index|
          ((value - mean) / denominator) * @gamma[index] + @beta[index]
        end
      end
    end
  end
end
