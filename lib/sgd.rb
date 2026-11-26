module NanoLLM
  class SGD
    attr_reader :learning_rate

    def initialize(learning_rate: 0.01)
      unless learning_rate.is_a?(Numeric) && learning_rate.positive? && learning_rate.finite?
        raise ArgumentError, "learning_rate must be a positive finite number"
      end

      @learning_rate = learning_rate
    end

    # Updates parameter arrays/hashes in place and returns the same parameter tree.
    # Numeric leaves are updated as: parameter -= learning_rate * gradient.
    def step(parameters, gradients)
      validate_structure!(parameters, gradients)
      update!(parameters, gradients)
      parameters
    end

    private


    def validate_structure!(parameters, gradients, path = "parameters")
      case parameters
      when Array
        unless gradients.is_a?(Array) && parameters.length == gradients.length
          raise ArgumentError, "Gradient shape mismatch at #{path}"
        end
        parameters.each_index do |index|
          validate_structure!(parameters[index], gradients[index], "#{path}[#{index}]")
        end
      when Hash
        unless gradients.is_a?(Hash) && parameters.keys.sort_by(&:to_s) == gradients.keys.sort_by(&:to_s)
          raise ArgumentError, "Gradient keys mismatch at #{path}"
        end
        parameters.each do |key, value|
          validate_structure!(value, gradients[key], "#{path}[#{key.inspect}]")
        end
      else
        unless parameters.is_a?(Numeric) && gradients.is_a?(Numeric)
          raise ArgumentError, "Parameters and gradients must have matching numeric structures at #{path}"
        end
      end
    end


    def update!(parameters, gradients)
      case parameters
      when Array
        parameters.each_index do |index|
          parameters[index] = updated_value(parameters[index], gradients[index])
        end
      when Hash
        parameters.each do |key, value|
          parameters[key] = updated_value(value, gradients[key])
        end
      end
    end


    def updated_value(parameter, gradient)
      case parameter
      when Array
        parameter.each_index.map { |index| updated_value(parameter[index], gradient[index]) }
      when Hash
        parameter.each_with_object({}) { |(key, value), result| result[key] = updated_value(value, gradient[key]) }
      else
        parameter - @learning_rate * gradient
      end
    end
  end
end
