# frozen_string_literal: true

module NanoLLM
  module Vector
    module_function

    def add(vector_a, vector_b)
      validate_same_length!(vector_a, vector_b)
      vector_a.each_index.map { |index| vector_a[index] + vector_b[index] }
    end

    def subtract(vector_a, vector_b)
      validate_same_length!(vector_a, vector_b)
      vector_a.each_index.map { |index| vector_a[index] - vector_b[index] }
    end

    def scale(vector, scalar)
      validate_vector!(vector)
      vector.map { |value| value * scalar }
    end

    def add_scaled!(target, vector, scalar)
      validate_same_length!(target, vector)
      target.each_index { |index| target[index] += scalar * vector[index] }
      target
    end

    def dot(vector_a, vector_b)
      validate_same_length!(vector_a, vector_b)
      vector_a.each_index.sum { |index| vector_a[index] * vector_b[index] }
    end

    def sum(vector)
      validate_vector!(vector)
      vector.sum
    end

    def magnitude(vector)
      Math.sqrt(dot(vector, vector))
    end

    def validate_vector!(vector)
      raise ArgumentError, 'expected a non-empty vector' unless vector.is_a?(Array) && !vector.empty?
      raise ArgumentError, 'vector elements must be numeric' unless vector.all?(Numeric)
    end

    def validate_same_length!(vector_a, vector_b)
      validate_vector!(vector_a)
      validate_vector!(vector_b)
      raise ArgumentError, 'vectors must have the same length' unless vector_a.length == vector_b.length
    end
    private_class_method :validate_vector!, :validate_same_length!
  end
end
