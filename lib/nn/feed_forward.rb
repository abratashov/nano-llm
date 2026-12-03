# frozen_string_literal: true

module NanoLLM
  module FeedForwardGradientHelpers
    private

    def empty_gradients(sequence_length)
      {
        input_gradient: Array.new(sequence_length) { Array.new(input_dim, 0.0) },
        weights_input_gradient: Array.new(input_dim) { Array.new(hidden_dim, 0.0) },
        bias_hidden_gradient: Array.new(hidden_dim, 0.0),
        weights_output_gradient: Array.new(hidden_dim) { Array.new(output_dim, 0.0) },
        bias_output_gradient: Array.new(output_dim, 0.0)
      }
    end

    def accumulate_vector_gradients(gradients, input, output_gradient, row)
      pre_activation = hidden_pre_activation(input)
      # ReLU keeps positive hidden pre-activations and zeros the rest.
      hidden = pre_activation.map { |value| value.positive? ? value : 0.0 }
      accumulate_output_gradients(gradients, hidden, output_gradient)
      hidden_gradient = backpropagate_hidden(pre_activation, output_gradient)
      accumulate_input_gradients(gradients, input, hidden_gradient, row)
    end

    def accumulate_output_gradients(gradients, hidden, output_gradient)
      hidden_dim.times do |hidden_index|
        output_dim.times do |output_index|
          gradients[:weights_output_gradient][hidden_index][output_index] +=
            hidden[hidden_index] * output_gradient[output_index]
        end
      end
      output_dim.times { |index| gradients[:bias_output_gradient][index] += output_gradient[index] }
    end

    def backpropagate_hidden(pre_activation, output_gradient)
      Array.new(hidden_dim) do |hidden_index|
        gradient = output_dim.times.sum do |output_index|
          weights_output[hidden_index][output_index] * output_gradient[output_index]
        end
        # ReLU's derivative blocks gradients for non-positive pre-activations.
        pre_activation[hidden_index].positive? ? gradient : 0.0
      end
    end

    def accumulate_input_gradients(gradients, input, hidden_gradient, row)
      accumulate_input_weights(gradients, input, hidden_gradient)
      input_dim.times do |input_index|
        gradients[:input_gradient][row][input_index] += input_gradient_at(input_index, hidden_gradient)
      end
      hidden_dim.times { |index| gradients[:bias_hidden_gradient][index] += hidden_gradient[index] }
    end

    def accumulate_input_weights(gradients, input, hidden_gradient)
      input_dim.times do |input_index|
        hidden_dim.times do |hidden_index|
          gradients[:weights_input_gradient][input_index][hidden_index] +=
            input[input_index] * hidden_gradient[hidden_index]
        end
      end
    end

    def input_gradient_at(input_index, hidden_gradient)
      hidden_dim.times.sum { |index| weights_input[input_index][index] * hidden_gradient[index] }
    end
  end

  class FeedForward
    include FeedForwardGradientHelpers

    attr_reader :input_dim, :hidden_dim, :output_dim, :weights_input, :bias_hidden, :weights_output, :bias_output

    def initialize(input_dim:, hidden_dim:, output_dim: input_dim, seed: nil)
      validate_dimensions!([input_dim, hidden_dim, output_dim])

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
      gradients = empty_gradients(inputs.length)
      inputs.each_with_index do |input, row|
        accumulate_vector_gradients(gradients, input, output_gradient[row], row)
      end

      gradients
    end

    private

    def validate_dimensions!(dimensions)
      valid = dimensions.all? { |value| value.is_a?(Integer) && value.positive? }
      raise ArgumentError, 'dimensions must be positive integers' unless valid
    end

    def forward_vector(input)
      # Apply ReLU to the hidden layer before the output projection.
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
        valid_output_vector?(vector)
      end
      raise ArgumentError, 'output_gradient must match input sequence and output dimensions' unless valid
    end

    def valid_output_vector?(vector)
      vector.is_a?(Array) && vector.length == output_dim &&
        vector.all? { |value| value.is_a?(Numeric) && value.finite? }
    end

    def initialize_weights(rows, columns, random)
      limit = Math.sqrt(6.0 / (rows + columns))
      Array.new(rows) do
        Array.new(columns) { (random.rand * (2.0 * limit)) - limit }
      end
    end

    def validate_inputs!(inputs)
      raise ArgumentError, 'inputs must be a non-empty array of vectors' unless inputs.is_a?(Array) && !inputs.empty?

      inputs.each do |vector|
        unless vector.is_a?(Array) && vector.length == input_dim && vector.all?(Numeric)
          raise ArgumentError,
                "each input vector must contain #{input_dim} numeric values"
        end
      end
    end
  end
end
