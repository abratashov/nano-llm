# frozen_string_literal: true

module NanoLLM
  module AdamTreeValidation
    private

    def validate_tree!(params, grads, path = 'parameters')
      case params
      when Array
        validate_array_tree!(params, grads, path)
      when Hash
        validate_hash_tree!(params, grads, path)
      else
        validate_numeric_leaf!(params, grads, path)
      end
    end

    def validate_array_tree!(params, grads, path)
      valid = grads.is_a?(Array) && params.length == grads.length
      raise ArgumentError, "Gradient shape mismatch at #{path}" unless valid

      params.each_index { |index| validate_tree!(params[index], grads[index], "#{path}[#{index}]") }
    end

    def validate_hash_tree!(params, grads, path)
      valid_keys = grads.is_a?(Hash) && params.keys.sort_by(&:to_s) == grads.keys.sort_by(&:to_s)
      raise ArgumentError, "Gradient keys mismatch at #{path}" unless valid_keys

      params.each { |key, value| validate_tree!(value, grads[key], "#{path}[#{key.inspect}]") }
    end

    def validate_numeric_leaf!(param, gradient, path)
      valid = param.is_a?(Numeric) && param.finite? && gradient.is_a?(Numeric) && gradient.finite?
      return if valid

      raise ArgumentError, "Parameters and gradients must be finite numeric leaves at #{path}"
    end
  end

  class Adam
    include AdamTreeValidation

    attr_reader :learning_rate, :steps

    def initialize(learning_rate: 0.001, beta1: 0.9, beta2: 0.999, epsilon: 1e-8)
      set_hyperparameters(learning_rate, beta1, beta2, epsilon)
      initialize_state
    end

    def learning_rate=(value)
      validate_positive!(value, 'learning_rate')
      @learning_rate = value.to_f
    end

    def step(parameters, gradients)
      validate_tree!(parameters, gradients)
      @steps += 1
      @first_moment = update_moment(@first_moment, gradients, @beta1, 1.0 - @beta1)
      @second_moment = update_moment(@second_moment, gradients, @beta2, 1.0 - @beta2, square: true)
      correction1 = 1.0 - (@beta1**@steps)
      correction2 = 1.0 - (@beta2**@steps)
      updated = apply_tree(parameters, @first_moment, @second_moment, correction1, correction2)
      parameters.replace(updated) if parameters.is_a?(Hash) || parameters.is_a?(Array)
      updated
    end

    private

    def validate_positive!(value, name)
      return if value.is_a?(Numeric) && value.positive? && value.finite?

      raise ArgumentError, "#{name} must be positive and finite"
    end

    def validate_range!(value, name)
      return if value.is_a?(Numeric) && value >= 0 && value < 1 && value.finite?

      raise ArgumentError, "#{name} must be in [0, 1)"
    end

    def set_hyperparameters(learning_rate, beta1, beta2, epsilon)
      validate_positive!(learning_rate, 'learning_rate')
      validate_range!(beta1, 'beta1')
      validate_range!(beta2, 'beta2')
      validate_positive!(epsilon, 'epsilon')
      @learning_rate = learning_rate.to_f
      @beta1 = beta1.to_f
      @beta2 = beta2.to_f
      @epsilon = epsilon.to_f
    end

    def initialize_state
      @steps = 0
      @first_moment = nil
      @second_moment = nil
    end

    def update_moment(moment, gradients, beta, factor, square: false)
      case gradients
      when Array
        update_array_moments(moment, gradients, beta, factor, square)
      when Hash
        update_hash_moments(moment, gradients, beta, factor, square)
      when Numeric
        update_numeric_moment(moment, gradients, beta, factor, square)
      end
    end

    def update_array_moments(moment, gradients, beta, factor, square)
      gradients.each_with_index.map do |gradient, index|
        update_moment(moment && moment[index], gradient, beta, factor, square: square)
      end
    end

    def update_hash_moments(moment, gradients, beta, factor, square)
      gradients.each_with_object({}) do |(key, gradient), output|
        output[key] = update_moment(moment && moment[key], gradient, beta, factor, square: square)
      end
    end

    def update_numeric_moment(moment, gradient, beta, factor, square)
      gradient_term = square ? gradient * gradient : gradient
      (beta * (moment || 0.0)) + (factor * gradient_term)
    end

    def apply_tree(params, first, second, correction1, correction2)
      case params
      when Array
        apply_array_tree(params, first, second, correction1, correction2)
      when Hash
        apply_hash_tree(params, first, second, correction1, correction2)
      else
        apply_leaf(params, first, second, correction1, correction2)
      end
    end

    def apply_array_tree(params, first, second, correction1, correction2)
      params.each_index do |index|
        params[index] = apply_tree(params[index], first[index], second[index], correction1, correction2)
      end
      params
    end

    def apply_hash_tree(params, first, second, correction1, correction2)
      params.each_key do |key|
        params[key] = apply_tree(params[key], first[key], second[key], correction1, correction2)
      end
      params
    end

    def apply_leaf(param, first, second, correction1, correction2)
      first_moment = first / correction1
      second_moment = second / correction2
      param - (@learning_rate * first_moment / (Math.sqrt(second_moment) + @epsilon))
    end
  end

  class AdamW < Adam
    def initialize(learning_rate: 0.001, weight_decay: 0.01, **)
      unless weight_decay.is_a?(Numeric) && weight_decay >= 0 && weight_decay.finite?
        raise ArgumentError,
              'weight_decay must be non-negative and finite'
      end

      @weight_decay = weight_decay.to_f
      super(learning_rate: learning_rate, **)
    end

    private

    def apply_leaf(param, first, second, correction1, correction2)
      first_moment = first / correction1
      second_moment = second / correction2
      decay = @weight_decay * param
      param - (@learning_rate * (decay + (first_moment / (Math.sqrt(second_moment) + @epsilon))))
    end
  end
end
