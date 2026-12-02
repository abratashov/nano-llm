# frozen_string_literal: true

# Mathematical functions used by nano-llm neural network components.
# This module depends only on Ruby's standard Math module.
module NanoLLM
  module MathFunctions
    module_function

    def relu(value)
      value.positive? ? value : 0.0
    end

    def relu_derivative(value)
      value.positive? ? 1.0 : 0.0
    end

    def sigmoid(value)
      if value >= 0
        1.0 / (1.0 + Math.exp(-value))
      else
        exp_value = Math.exp(value)
        exp_value / (1.0 + exp_value)
      end
    end

    def sigmoid_derivative(value)
      activated = sigmoid(value)
      activated * (1.0 - activated)
    end

    def tanh(value)
      Math.tanh(value)
    end

    def tanh_derivative(value)
      activated = tanh(value)
      1.0 - (activated * activated)
    end

    # Converts a vector of logits into probabilities. Subtracting the maximum
    # value prevents overflow when exponentiating large logits.
    def softmax(logits, temperature: 1.0)
      validate_vector!(logits)
      raise ArgumentError, 'softmax requires a non-empty vector' if logits.empty?
      validate_temperature!(temperature)

      max_logit = logits.max
      exponentials = logits.map { |value| Math.exp((value - max_logit) / temperature) }
      total = exponentials.sum
      exponentials.map { |value| value / total }
    end

    # Cross-entropy for a single prediction. target can be either the index of
    # the correct class or a probability distribution matching predictions.
    def cross_entropy(predictions, target, epsilon: 1e-12)
      validate_vector!(predictions)
      raise ArgumentError, 'predictions must be non-empty' if predictions.empty?

      if target.is_a?(Integer)
        class_cross_entropy(predictions, target, epsilon)
      else
        distribution_cross_entropy(predictions, target, epsilon)
      end
    end

    def class_cross_entropy(predictions, target, epsilon)
      raise ArgumentError, 'target index is out of range' unless target.between?(0, predictions.length - 1)

      -Math.log([predictions[target], epsilon].max)
    end
    private_class_method :class_cross_entropy

    def distribution_cross_entropy(predictions, target, epsilon)
      validate_vector!(target)
      raise ArgumentError, 'target and predictions must have the same length' unless target.length == predictions.length

      target.each_with_index.sum do |target_probability, index|
        target_probability.zero? ? 0.0 : -target_probability * Math.log([predictions[index], epsilon].max)
      end
    end
    private_class_method :distribution_cross_entropy

    def validate_vector!(vector)
      return if vector.is_a?(Array) && vector.all?(Numeric)

      raise ArgumentError, 'expected an array of numeric values'
    end

    def validate_temperature!(temperature)
      valid = temperature.is_a?(Numeric) && temperature.real? && temperature.finite? && temperature.positive?
      raise ArgumentError, 'temperature must be a positive finite number' unless valid
    end
    private_class_method :validate_vector!, :validate_temperature!
  end
end
