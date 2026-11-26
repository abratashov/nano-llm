module NanoLLM
  class SelfAttention
    attr_reader :weights

    def initialize(embedding_dim:, seed: 42)
      unless embedding_dim.is_a?(Integer) && embedding_dim.positive?
        raise ArgumentError, "embedding_dim must be a positive integer"
      end
      @embedding_dim = embedding_dim
      random = Random.new(seed)
      limit = 1.0 / Math.sqrt(embedding_dim)
      @weights = %i[q k v o].to_h do |name|
        [name, Array.new(embedding_dim) { Array.new(embedding_dim) { random.rand * 2 * limit - limit } }]
      end
    end

    # Input: sequence of vectors. Output: context-aware vectors of the same shape.
    def forward(inputs)
      validate_inputs!(inputs)
      queries = project(inputs, @weights[:q])
      keys = project(inputs, @weights[:k])
      values = project(inputs, @weights[:v])

      inputs.each_index.map do |i|
        scores = (0..i).map { |j| dot(queries[i], keys[j]) / Math.sqrt(@embedding_dim) }
        probabilities = softmax(scores)
        context = Array.new(@embedding_dim, 0.0)
        probabilities.each_with_index do |probability, j|
          @embedding_dim.times { |d| context[d] += probability * values[j][d] }
        end
        multiply_vector(context, @weights[:o])
      end
    end

    private

    def validate_inputs!(inputs)
      valid = inputs.is_a?(Array) && !inputs.empty? && inputs.all? do |row|
        row.is_a?(Array) && row.length == @embedding_dim && row.all? { |value| value.is_a?(Numeric) }
      end
      raise ArgumentError, "inputs must be a non-empty array of numeric vectors with embedding_dim values" unless valid
    end

    def project(inputs, weight)
      inputs.map { |row| multiply_vector(row, weight) }
    end

    def multiply_vector(vector, matrix)
      matrix.transpose.map { |column| dot(vector, column) }
    end

    def dot(a, b)
      a.each_index.sum { |i| a[i] * b[i] }
    end

    def softmax(values)
      max = values.max
      exponents = values.map { |value| Math.exp(value - max) }
      total = exponents.sum
      exponents.map { |value| value / total }
    end
  end
end
