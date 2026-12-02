# frozen_string_literal: true

module NanoLLM
  class PositionalEncoding
    attr_reader :embedding_dim, :max_length

    def initialize(embedding_dim:, max_length:)
      validate_dimension!(embedding_dim)
      validate_max_length!(max_length)

      @embedding_dim = embedding_dim
      @max_length = max_length
      @encoding = Array.new(max_length) { |position| encode_position(position) }
    end

    def at(position)
      validate_position(position)
      @encoding[position].dup
    end

    def forward(sequence_length)
      unless sequence_length.is_a?(Integer) && sequence_length.positive?
        raise ArgumentError,
              'sequence_length must be a positive integer'
      end
      raise ArgumentError, 'sequence_length exceeds max_length' if sequence_length > max_length

      @encoding.first(sequence_length).map(&:dup)
    end

    private

    def validate_dimension!(dimension)
      return if dimension.is_a?(Integer) && dimension.positive?

      raise ArgumentError, 'embedding_dim must be a positive integer'
    end

    def validate_max_length!(length)
      return if length.is_a?(Integer) && length.positive?

      raise ArgumentError, 'max_length must be a positive integer'
    end

    def validate_position(position)
      return if position.is_a?(Integer) && position >= 0 && position < max_length

      raise ArgumentError, "position must be between 0 and #{max_length - 1}"
    end

    def encode_position(position)
      Array.new(embedding_dim) do |dimension|
        pair_index = dimension / 2
        angle = position / (10_000.0**(2.0 * pair_index / embedding_dim))
        dimension.even? ? Math.sin(angle) : Math.cos(angle)
      end
    end
  end
end
