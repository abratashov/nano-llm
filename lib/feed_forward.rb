module NanoLLM
  class FeedForward
    attr_reader :input_dim, :hidden_dim, :output_dim
    attr_reader :weights_input, :bias_hidden, :weights_output, :bias_output

    def initialize(input_dim:, hidden_dim:, output_dim: input_dim, seed: nil)
      dimensions = [input_dim, hidden_dim, output_dim]
      unless dimensions.all? { |value| value.is_a?(Integer) && value.positive? }
        raise ArgumentError, "dimensions must be positive integers"
      end

      @input_dim = input_dim
      @hidden_dim = hidden_dim
      @output_dim = output_dim
      random = Random.new(seed)

      @weights_input = initialize_weights(input_dim, hidden_dim, random)
      @bias_hidden = Array.new(hidden_dim, 0.0)
      @weights_output = initialize_weights(hidden_dim, output_dim, random)
      @bias_output = Array.new(output_dim, 0.0)
    end

    def forward(inputs)
      validate_inputs!(inputs)

      inputs.map do |input|
        hidden = Array.new(hidden_dim, 0.0)

        hidden_dim.times do |j|
          sum = bias_hidden[j]
          input_dim.times { |i| sum += input[i] * weights_input[i][j] }
          hidden[j] = sum.positive? ? sum : 0.0
        end

        Array.new(output_dim) do |j|
          sum = bias_output[j]
          hidden_dim.times { |i| sum += hidden[i] * weights_output[i][j] }
          sum
        end
      end
    end

    private

    def initialize_weights(rows, columns, random)
      limit = Math.sqrt(6.0 / (rows + columns))
      Array.new(rows) do
        Array.new(columns) { random.rand * (2.0 * limit) - limit }
      end
    end

    def validate_inputs!(inputs)
      unless inputs.is_a?(Array) && !inputs.empty?
        raise ArgumentError, "inputs must be a non-empty array of vectors"
      end

      inputs.each do |vector|
        unless vector.is_a?(Array) && vector.length == input_dim && vector.all? { |v| v.is_a?(Numeric) }
          raise ArgumentError, "each input vector must contain #{input_dim} numeric values"
        end
      end
    end
  end
end
