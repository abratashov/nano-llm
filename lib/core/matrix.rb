# frozen_string_literal: true

require_relative 'vector'

module NanoLLM
  module Matrix
    module_function

    def shape(matrix)
      validate_matrix!(matrix)
      [matrix.length, matrix.first.length]
    end

    def add(matrix_a, matrix_b)
      validate_same_shape!(matrix_a, matrix_b)
      matrix_a.each_index.map { |row| NanoLLM::Vector.add(matrix_a[row], matrix_b[row]) }
    end

    def subtract(matrix_a, matrix_b)
      validate_same_shape!(matrix_a, matrix_b)
      matrix_a.each_index.map { |row| NanoLLM::Vector.subtract(matrix_a[row], matrix_b[row]) }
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

    def multiply(matrix_a, matrix_b)
      validate_matrix!(matrix_a)
      validate_matrix!(matrix_b)
      matrix_a_rows, matrix_a_cols = shape(matrix_a)
      matrix_b_rows, matrix_b_cols = shape(matrix_b)
      raise ArgumentError, 'matrix dimensions are incompatible for multiplication' unless matrix_a_cols == matrix_b_rows

      multiply_rows(matrix_a, transpose(matrix_b), matrix_b_cols, matrix_a_rows)
    end

    def multiply_rows(matrix, transposed_matrix, column_count, row_count)
      Array.new(row_count) do |row|
        Array.new(column_count) do |column|
          NanoLLM::Vector.dot(matrix[row], transposed_matrix[column])
        end
      end
    end
    private_class_method :multiply_rows

    def validate_matrix!(matrix)
      validate_non_empty_rows!(matrix)
      validate_row_lengths!(matrix)
      validate_numeric_elements!(matrix)
    end

    def validate_non_empty_rows!(matrix)
      valid = matrix.is_a?(Array) && !matrix.empty? && matrix.all? { |row| row.is_a?(Array) && !row.empty? }
      raise ArgumentError, 'expected a non-empty matrix' unless valid
    end

    def validate_row_lengths!(matrix)
      row_length = matrix.first.length
      raise ArgumentError, 'matrix rows must have equal length' unless matrix.all? { |row| row.length == row_length }
    end

    def validate_numeric_elements!(matrix)
      raise ArgumentError, 'matrix elements must be numeric' unless matrix.flatten.all?(Numeric)
    end

    def validate_same_shape!(matrix_a, matrix_b)
      validate_matrix!(matrix_a)
      validate_matrix!(matrix_b)
      raise ArgumentError, 'matrices must have the same shape' unless shape(matrix_a) == shape(matrix_b)
    end
    private_class_method :validate_matrix!, :validate_same_shape!, :validate_non_empty_rows!,
                         :validate_row_lengths!, :validate_numeric_elements!
  end
end
