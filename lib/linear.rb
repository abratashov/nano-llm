# frozen_string_literal: true

module NanoLLM
  # Fully connected linear layer: y = xW + b.
  # Weight layout is [input_dim, output_dim].
  class Linear
    attr_reader :input_dim, :output_dim, :weights, :bias

    def initialize(input_dim:, output_dim:, weights: nil, bias: nil)
      valid_dimensions = [input_dim, output_dim].all? { |value| value.is_a?(Integer) && value.positive? }
      raise ArgumentError, 'input_dim and output_dim must be positive integers' unless valid_dimensions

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
      inputs = sequence?(input) ? input : [input]
      gradients = sequence?(output_gradient) ? output_gradient : [output_gradient]
      validate_output_gradient!(output_gradient, sequence?(input) ? input.length : nil)
      gradients_for(inputs, gradients, sequence?(input))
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
      valid = if sequence?(input)
                input.all? { |vector| valid_vector?(vector, @input_dim) }
              else
                valid_vector?(input, @input_dim)
              end
      raise ArgumentError, "input must be a vector or sequence of vectors of dimension #{@input_dim}" unless valid
    end

    def valid_vector?(vector, dimension)
      vector.is_a?(Array) && vector.length == dimension && vector.all? { |value| value.is_a?(Numeric) && value.finite? }
    end

    def validate_output_gradient!(gradient, sequence_length)
      valid = if sequence_length
                gradient.is_a?(Array) && gradient.length == sequence_length &&
                  gradient.all? { |vector| valid_vector?(vector, @output_dim) }
              else
                valid_vector?(gradient, @output_dim)
              end
      raise ArgumentError, 'output_gradient has invalid shape or values' unless valid
    end

    def validate_parameters!
      validate_weights!
      validate_bias!
    end

    def validate_weights!
      valid = @weights.is_a?(Array) && @weights.length == @input_dim &&
              @weights.all? { |row| valid_vector?(row, @output_dim) }
      raise ArgumentError, "weights must have shape [#{@input_dim}, #{@output_dim}] and numeric values" unless valid
    end

    def validate_bias!
      return if valid_vector?(@bias, @output_dim)

      raise ArgumentError, "bias must have dimension #{@output_dim} and numeric values"
    end

    def gradients_for(inputs, gradients, sequence_input)
      input_gradient = Array.new(inputs.length) { Array.new(@input_dim, 0.0) }
      weight_gradient = Array.new(@input_dim) { Array.new(@output_dim, 0.0) }
      bias_gradient = Array.new(@output_dim, 0.0)
      accumulate_gradients(inputs, gradients, input_gradient, weight_gradient, bias_gradient)
      input_gradient = input_gradient.first unless sequence_input
      { input_gradient: input_gradient, weight_gradient: weight_gradient, bias_gradient: bias_gradient }
    end

    def accumulate_gradients(inputs, gradients, input_gradient, weight_gradient, bias_gradient)
      inputs.each_with_index do |vector, row|
        accumulate_row_gradients(vector, gradients[row], input_gradient[row], weight_gradient, bias_gradient)
      end
    end

    def accumulate_row_gradients(vector, output_gradient, input_gradient, weight_gradient, bias_gradient)
      accumulate_weight_gradient(vector, output_gradient, weight_gradient)
      input_gradient.replace(input_gradient_for(output_gradient))
      @output_dim.times { |index| bias_gradient[index] += output_gradient[index] }
    end

    def accumulate_weight_gradient(vector, output_gradient, weight_gradient)
      @input_dim.times do |input_index|
        @output_dim.times do |output_index|
          weight_gradient[input_index][output_index] += vector[input_index] * output_gradient[output_index]
        end
      end
    end

    def input_gradient_for(output_gradient)
      @weights.map do |row|
        row.each_with_index.sum { |weight, index| weight * output_gradient[index] }
      end
    end
  end
end
