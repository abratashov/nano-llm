module NanoLLM
  class LayerNorm
    def initialize(dim:, epsilon: 1e-5)
      raise ArgumentError, "dim must be a positive integer" unless dim.is_a?(Integer) && dim.positive?
      raise ArgumentError, "epsilon must be positive" unless epsilon.is_a?(Numeric) && epsilon.positive?

      @dim = dim
      @epsilon = epsilon
      @gamma = Array.new(dim, 1.0)
      @beta = Array.new(dim, 0.0)
    end

    attr_reader :gamma, :beta

    def forward(inputs)
      validate_inputs(inputs)
      inputs.map do |vector|
        mean = vector.sum / @dim
        variance = vector.sum { |value| (value - mean)**2 } / @dim
        scale = 1.0 / Math.sqrt(variance + @epsilon)
        vector.each_with_index.map { |value, i| (value - mean) * scale * @gamma[i] + @beta[i] }
      end
    end

    private

    def validate_inputs(inputs)
      unless inputs.is_a?(Array) && inputs.all? { |v| v.is_a?(Array) && v.length == @dim && v.all? { |x| x.is_a?(Numeric) } }
        raise ArgumentError, "inputs must be an array of numeric vectors with dimension #{@dim}"
      end
    end
  end
end
