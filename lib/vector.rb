# frozen_string_literal: true

module NanoLLM
  module Vector
    module_function

    def add(a, b)
      validate_same_length!(a, b)
      a.each_index.map { |i| a[i] + b[i] }
    end

    def subtract(a, b)
      validate_same_length!(a, b)
      a.each_index.map { |i| a[i] - b[i] }
    end

    def scale(vector, scalar)
      validate_vector!(vector)
      vector.map { |value| value * scalar }
    end

    def dot(a, b)
      validate_same_length!(a, b)
      a.each_index.sum { |i| a[i] * b[i] }
    end

    def sum(vector)
      validate_vector!(vector)
      vector.sum
    end

    def magnitude(vector)
      Math.sqrt(dot(vector, vector))
    end

    def validate_vector!(vector)
      raise ArgumentError, "expected a non-empty vector" unless vector.is_a?(Array) && !vector.empty?
      raise ArgumentError, "vector elements must be numeric" unless vector.all? { |value| value.is_a?(Numeric) }
    end

    def validate_same_length!(a, b)
      validate_vector!(a)
      validate_vector!(b)
      raise ArgumentError, "vectors must have the same length" unless a.length == b.length
    end
    private_class_method :validate_vector!, :validate_same_length!
  end
end
