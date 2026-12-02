# frozen_string_literal: true

module NanoLLM
  class SGD
    attr_reader :learning_rate

    def initialize(learning_rate: 0.01)
      unless learning_rate.is_a?(Numeric) && learning_rate.positive? && learning_rate.finite?
        raise ArgumentError,
              'learning_rate must be a positive finite number'
      end

      @learning_rate = learning_rate.to_f
    end

    # Mutates numeric leaves in the supplied parameter tree in place.
    def step(parameters, gradients)
      validate_structure!(parameters, gradients)
      update!(parameters, gradients)
      parameters
    end

    private

    def validate_structure!(parameters, gradients, path = 'parameters')
      case parameters
      when Array
        validate_array_structure!(parameters, gradients, path)
      when Hash
        validate_hash_structure!(parameters, gradients, path)
      else
        validate_numeric_leaf!(parameters, gradients, path)
      end
    end

    def validate_array_structure!(parameters, gradients, path)
      valid = gradients.is_a?(Array) && parameters.length == gradients.length
      raise ArgumentError, "Gradient shape mismatch at #{path}" unless valid

      parameters.each_index do |index|
        validate_structure!(parameters[index], gradients[index], "#{path}[#{index}]")
      end
    end

    def validate_hash_structure!(parameters, gradients, path)
      valid_keys = gradients.is_a?(Hash) && parameters.keys.sort_by(&:to_s) == gradients.keys.sort_by(&:to_s)
      raise ArgumentError, "Gradient keys mismatch at #{path}" unless valid_keys

      parameters.each { |key, value| validate_structure!(value, gradients[key], "#{path}[#{key.inspect}]") }
    end

    def validate_numeric_leaf!(parameter, gradient, path)
      valid = parameter.is_a?(Numeric) && parameter.finite? && gradient.is_a?(Numeric) && gradient.finite?
      return if valid

      raise ArgumentError, "Parameters and gradients must have matching finite numeric leaves at #{path}"
    end

    def update!(parameters, gradients)
      case parameters
      when Array
        update_array!(parameters, gradients)
      when Hash
        update_hash!(parameters, gradients)
      end
    end

    def update_array!(parameters, gradients)
      parameters.each_index do |index|
        value = parameters[index]
        if value.is_a?(Array) || value.is_a?(Hash)
          update!(value, gradients[index])
        else
          parameters[index] -= @learning_rate * gradients[index]
        end
      end
    end

    def update_hash!(parameters, gradients)
      parameters.each_key do |key|
        value = parameters[key]
        if value.is_a?(Array) || value.is_a?(Hash)
          update!(value, gradients[key])
        else
          parameters[key] = value - (@learning_rate * gradients[key])
        end
      end
    end
  end
end
