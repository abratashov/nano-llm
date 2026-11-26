# frozen_string_literal: true


require_relative "vector"

module NanoLLM
  module Matrix
    module_function

    def shape(matrix)
      validate_matrix!(matrix)
      [matrix.length, matrix.first.length]
    end

    def add(a, b)
      validate_same_shape!(a, b)
      a.each_index.map { |row| NanoLLM::Vector.add(a[row], b[row]) }
    end

    def subtract(a, b)
      validate_same_shape!(a, b)
      a.each_index.map { |row| NanoLLM::Vector.subtract(a[row], b[row]) }
    end

    def scale(matrix, scalar)
      validate_matrix!(matrix)
      matrix.map { |row| NanoLLM::Vector.scale(row, scalar) }
    end

    def transpose(matrix)
      validate_matrix!(matrix)
      rows, cols = shape(matrix)
      Array.new(cols) { |col| Array.new(rows) { |row| matrix[row][col] } }
    end

    def multiply(a, b)
      validate_matrix!(a)
      validate_matrix!(b)
      a_rows, a_cols = shape(a)
      b_rows, b_cols = shape(b)
      raise ArgumentError, "matrix dimensions are incompatible for multiplication" unless a_cols == b_rows

      b_transposed = transpose(b)
      Array.new(a_rows) do |row|
        Array.new(b_cols) do |col|
          NanoLLM::Vector.dot(a[row], b_transposed[col])
        end
      end
    end

    def validate_matrix!(matrix)
      unless matrix.is_a?(Array) && !matrix.empty? && matrix.all? { |row| row.is_a?(Array) && !row.empty? }
        raise ArgumentError, "expected a non-empty matrix"
      end
      row_length = matrix.first.length
      raise ArgumentError, "matrix rows must have equal length" unless matrix.all? { |row| row.length == row_length }
      raise ArgumentError, "matrix elements must be numeric" unless matrix.flatten.all? { |value| value.is_a?(Numeric) }
    end

    def validate_same_shape!(a, b)
      validate_matrix!(a)
      validate_matrix!(b)
      raise ArgumentError, "matrices must have the same shape" unless shape(a) == shape(b)
    end
    private_class_method :validate_matrix!, :validate_same_shape!
  end
end
