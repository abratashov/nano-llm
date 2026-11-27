module NanoLLM
  class Adam
    attr_reader :learning_rate, :steps

    def initialize(learning_rate: 0.001, beta1: 0.9, beta2: 0.999, epsilon: 1e-8)
      validate_positive!(learning_rate, "learning_rate")
      validate_range!(beta1, "beta1")
      validate_range!(beta2, "beta2")
      validate_positive!(epsilon, "epsilon")
      @learning_rate = learning_rate.to_f
      @beta1, @beta2, @epsilon = beta1.to_f, beta2.to_f, epsilon.to_f
      @steps, @first_moment, @second_moment = 0, nil, nil
    end

    def learning_rate=(value)
      validate_positive!(value, "learning_rate")
      @learning_rate = value.to_f
    end

    def step(parameters, gradients)
      validate_tree!(parameters, gradients)
      @steps += 1
      @first_moment = update_moment(@first_moment, gradients, @beta1, 1.0 - @beta1)
      @second_moment = update_moment(@second_moment, gradients, @beta2, 1.0 - @beta2, square: true)
      correction1, correction2 = 1.0 - @beta1**@steps, 1.0 - @beta2**@steps
      updated = apply_tree(parameters, @first_moment, @second_moment, correction1, correction2)
      parameters.replace(updated) if parameters.is_a?(Hash) || parameters.is_a?(Array)
      updated
    end


    private
    def validate_positive!(value, name)
      unless value.is_a?(Numeric) && value.positive? && value.finite?
        raise ArgumentError, "#{name} must be positive and finite"
      end
    end
    def validate_range!(value, name)
      unless value.is_a?(Numeric) && value >= 0 && value < 1 && value.finite?
        raise ArgumentError, "#{name} must be in [0, 1)"
      end
    end
    def validate_tree!(params, grads, path = "parameters")
      case params
      when Array
        raise ArgumentError, "Gradient shape mismatch at #{path}" unless grads.is_a?(Array) && params.length == grads.length
        params.each_index { |i| validate_tree!(params[i], grads[i], "#{path}[#{i}]") }
      when Hash
        raise ArgumentError, "Gradient keys mismatch at #{path}" unless grads.is_a?(Hash) && params.keys.sort_by(&:to_s) == grads.keys.sort_by(&:to_s)
        params.each { |k, v| validate_tree!(v, grads[k], "#{path}[#{k.inspect}]") }
      else
        raise ArgumentError, "Parameters and gradients must be finite numeric leaves at #{path}" unless params.is_a?(Numeric) && params.finite? && grads.is_a?(Numeric) && grads.finite?
      end
    end
    def update_moment(moment, gradients, beta, factor, square: false)
      case gradients
      when Array
        gradients.each_with_index.map { |g, i| update_moment(moment && moment[i], g, beta, factor, square: square) }
      when Hash
        gradients.each_with_object({}) { |(k, g), out| out[k] = update_moment(moment && moment[k], g, beta, factor, square: square) }
      when Numeric
        beta * (moment || 0.0) + factor * (square ? gradients * gradients : gradients)
      end
    end
    def apply_tree(params, first, second, correction1, correction2)
      case params
      when Array
        params.each_index { |i| params[i] = apply_tree(params[i], first[i], second[i], correction1, correction2) }
        params
      when Hash
        params.each_key { |k| params[k] = apply_tree(params[k], first[k], second[k], correction1, correction2) }
        params
      else
        m, v = first / correction1, second / correction2
        params - @learning_rate * m / (Math.sqrt(v) + @epsilon)
      end
    end

  end


  class AdamW < Adam
    def initialize(learning_rate: 0.001, weight_decay: 0.01, **options)
      unless weight_decay.is_a?(Numeric) && weight_decay >= 0 && weight_decay.finite?
        raise ArgumentError, "weight_decay must be non-negative and finite"
      end
      @weight_decay = weight_decay.to_f
      super(learning_rate: learning_rate, **options)
    end

    private
    def apply_tree(params, first, second, correction1, correction2)
      case params
      when Array
        params.each_index { |i| params[i] = apply_tree(params[i], first[i], second[i], correction1, correction2) }
        params
      when Hash
        params.each_key { |k| params[k] = apply_tree(params[k], first[k], second[k], correction1, correction2) }
        params
      else
        m, v = first / correction1, second / correction2
        params - @learning_rate * (@weight_decay * params + m / (Math.sqrt(v) + @epsilon))
      end
    end
  end
end
