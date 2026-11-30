module NanoLLM
  # Fully connected linear layer: y = xW + b.
  # Weight layout is [input_dim, output_dim].
  class Linear
    attr_reader :input_dim, :output_dim, :weights, :bias

    def initialize(input_dim:, output_dim:, weights: nil, bias: nil)
      unless [input_dim, output_dim].all? { |value| value.is_a?(Integer) && value.positive? }
        raise ArgumentError, "input_dim and output_dim must be positive integers"
      end

      @input_dim = input_dim
      @output_dim = output_dim
      @weights = weights || Array.new(input_dim) { Array.new(output_dim, 0.0) }
      @bias = bias || Array.new(output_dim, 0.0)
      validate_parameters!
    end

    def forward(input)
      validate_input!(input)
      if sequence?(input)
        input.map { |vector| project(vector) }
      else
        project(input)
      end
    end

    # Computes gradients for a given input and upstream gradient (dL/doutput).
    # Returns input_gradient, weight_gradient, and bias_gradient.
    def backward(input, output_gradient)
      validate_input!(input)
      expected_shape = sequence?(input) ? input.length : nil
      validate_output_gradient!(output_gradient, expected_shape)

      inputs = sequence?(input) ? input : [input]
      gradients = sequence?(output_gradient) ? output_gradient : [output_gradient]
      input_gradient = Array.new(inputs.length) { Array.new(@input_dim, 0.0) }
      weight_gradient = Array.new(@input_dim) { Array.new(@output_dim, 0.0) }
      bias_gradient = Array.new(@output_dim, 0.0)

      inputs.each_with_index do |vector, row|
        @input_dim.times do |i|
          @output_dim.times do |j|
            weight_gradient[i][j] += vector[i] * gradients[row][j]
            input_gradient[row][i] += @weights[i][j] * gradients[row][j]
          end
        end
        @output_dim.times { |j| bias_gradient[j] += gradients[row][j] }
      end

      input_gradient = input_gradient.first unless sequence?(input)
      { input_gradient: input_gradient, weight_gradient: weight_gradient, bias_gradient: bias_gradient }
    end

    private

    def project(vector)
      Array.new(@output_dim) do |j|
        sum = 0
        @input_dim.times { |i| sum += vector[i] * @weights[i][j] }
        sum + @bias[j]
      end
    end

    def sequence?(value)
      value.is_a?(Array) && !value.empty? && value.first.is_a?(Array)
    end

    def validate_input!(input)
      valid_vector = lambda do |vector|
        vector.is_a?(Array) && vector.length == @input_dim && vector.all? { |v| v.is_a?(Numeric) && v.finite? }
      end
      valid = if sequence?(input)
                input.all?(&valid_vector)
              else
                valid_vector.call(input)
              end
      raise ArgumentError, "input must be a vector or sequence of vectors of dimension #{@input_dim}" unless valid
    end

    def validate_output_gradient!(gradient, sequence_length)
      valid_vector = lambda do |vector|
        vector.is_a?(Array) && vector.length == @output_dim && vector.all? { |v| v.is_a?(Numeric) && v.finite? }
      end
      valid = if sequence_length
                gradient.is_a?(Array) && gradient.length == sequence_length && gradient.all?(&valid_vector)
              else
                valid_vector.call(gradient)
              end
      raise ArgumentError, "output_gradient has invalid shape or values" unless valid
    end

    def validate_parameters!
      unless @weights.is_a?(Array) && @weights.length == @input_dim && @weights.all? { |row| row.is_a?(Array) && row.length == @output_dim && row.all? { |v| v.is_a?(Numeric) && v.finite? } }
        raise ArgumentError, "weights must have shape [#{@input_dim}, #{@output_dim}] and numeric values"
      end
      unless @bias.is_a?(Array) && @bias.length == @output_dim && @bias.all? { |v| v.is_a?(Numeric) && v.finite? }
        raise ArgumentError, "bias must have dimension #{@output_dim} and numeric values"
      end
    end
  end
end
