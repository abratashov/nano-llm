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
      inputs.map { |input| forward_vector(input) }
    end


    # Backpropagates through the two linear layers and ReLU.
    # Inputs and output_gradient are sequences of vectors.
    # Gradients are summed across sequence positions (not averaged).
    def backward(inputs, output_gradient)
      validate_inputs!(inputs)
      validate_output_gradient!(output_gradient, inputs.length)

      input_gradient = Array.new(inputs.length) { Array.new(input_dim, 0.0) }
      weights_input_gradient = Array.new(input_dim) { Array.new(hidden_dim, 0.0) }
      bias_hidden_gradient = Array.new(hidden_dim, 0.0)
      weights_output_gradient = Array.new(hidden_dim) { Array.new(output_dim, 0.0) }
      bias_output_gradient = Array.new(output_dim, 0.0)


      inputs.each_with_index do |input, row|
        pre_activation = hidden_pre_activation(input)
        hidden = pre_activation.map { |value| value.positive? ? value : 0.0 }

        # Gradients for the output linear layer.
        hidden_dim.times do |i|
          output_dim.times do |j|
            weights_output_gradient[i][j] += hidden[i] * output_gradient[row][j]
          end
        end
        output_dim.times { |j| bias_output_gradient[j] += output_gradient[row][j] }

        # Propagate through W2 and ReLU.
        hidden_gradient = Array.new(hidden_dim, 0.0)
        hidden_dim.times do |i|
          output_dim.times do |j|
            hidden_gradient[i] += weights_output[i][j] * output_gradient[row][j]
          end
          hidden_gradient[i] = 0.0 unless pre_activation[i].positive?
        end

        # Gradients for the input linear layer and the original input.
        input_dim.times do |i|
          hidden_dim.times do |j|
            weights_input_gradient[i][j] += input[i] * hidden_gradient[j]
            input_gradient[row][i] += weights_input[i][j] * hidden_gradient[j]
          end
        end
        hidden_dim.times { |j| bias_hidden_gradient[j] += hidden_gradient[j] }
      end


      {
        input_gradient: input_gradient,
        weights_input_gradient: weights_input_gradient,
        bias_hidden_gradient: bias_hidden_gradient,
        weights_output_gradient: weights_output_gradient,
        bias_output_gradient: bias_output_gradient
      }
    end

    private


    def forward_vector(input)
      hidden = hidden_pre_activation(input).map { |value| value.positive? ? value : 0.0 }
      Array.new(output_dim) do |j|
        sum = 0
        hidden_dim.times { |i| sum += hidden[i] * weights_output[i][j] }
        bias_output[j] + sum
      end
    end

    def hidden_pre_activation(input)
      Array.new(hidden_dim) do |j|
        sum = 0
        input_dim.times { |i| sum += input[i] * weights_input[i][j] }
        bias_hidden[j] + sum
      end
    end

    def validate_output_gradient!(gradient, sequence_length)
      valid = gradient.is_a?(Array) && gradient.length == sequence_length && gradient.all? do |vector|
        vector.is_a?(Array) && vector.length == output_dim && vector.all? { |value| value.is_a?(Numeric) && value.finite? }
      end
      raise ArgumentError, "output_gradient must match input sequence and output dimensions" unless valid
    end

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
