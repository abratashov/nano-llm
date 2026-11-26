module NanoLLM
  class SGD
    attr_reader :learning_rate

    def initialize(learning_rate: 0.01)
      unless learning_rate.is_a?(Numeric) && learning_rate.positive? && learning_rate.finite?
        raise ArgumentError, "learning_rate must be a positive finite number"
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
    def validate_structure!(parameters, gradients, path = "parameters")
      case parameters
      when Array
        raise ArgumentError, "Gradient shape mismatch at #{path}" unless gradients.is_a?(Array) && parameters.length == gradients.length
        parameters.each_index { |i| validate_structure!(parameters[i], gradients[i], "#{path}[#{i}]") }
      when Hash
        unless gradients.is_a?(Hash) && parameters.keys.sort_by(&:to_s) == gradients.keys.sort_by(&:to_s)
          raise ArgumentError, "Gradient keys mismatch at #{path}"
        end
        parameters.each { |key, value| validate_structure!(value, gradients[key], "#{path}[#{key.inspect}]") }
      else
        unless parameters.is_a?(Numeric) && parameters.finite? && gradients.is_a?(Numeric) && gradients.finite?
          raise ArgumentError, "Parameters and gradients must have matching finite numeric leaves at #{path}"
        end
      end
    end

    def update!(parameters, gradients)
      case parameters
      when Array
        parameters.each_index do |i|
          if parameters[i].is_a?(Array) || parameters[i].is_a?(Hash)
            update!(parameters[i], gradients[i])
          else
            parameters[i] -= @learning_rate * gradients[i]
          end
        end
      when Hash
        parameters.each_key do |key|
          value = parameters[key]
          if value.is_a?(Array) || value.is_a?(Hash)
            update!(value, gradients[key])
          else
            parameters[key] = value - @learning_rate * gradients[key]
          end
        end
      end
    end
  end
end
