module NanoLLM
  class MultiHeadAttention
    attr_reader :weights, :embedding_dim, :num_heads, :head_dim

    def initialize(embedding_dim:, num_heads:, seed: 42)
      unless embedding_dim.is_a?(Integer) && embedding_dim.positive?
        raise ArgumentError, "embedding_dim must be a positive integer"
      end
      unless num_heads.is_a?(Integer) && num_heads.positive?
        raise ArgumentError, "num_heads must be a positive integer"
      end
      unless (embedding_dim % num_heads).zero?
        raise ArgumentError, "embedding_dim must be divisible by num_heads"
      end

      @embedding_dim = embedding_dim
      @num_heads = num_heads
      @head_dim = embedding_dim / num_heads
      random = Random.new(seed)
      limit = 1.0 / Math.sqrt(embedding_dim)

      @weights = {
        heads: Array.new(num_heads) do
          %i[q k v].to_h do |name|
            [name, random_matrix(embedding_dim, @head_dim, random, limit)]
          end
        end,
        output: random_matrix(embedding_dim, embedding_dim, random, limit)
      }
    end

    # Input and output are sequences of embedding_dim-sized vectors.
    # Causal masking prevents each position from attending to future positions.
    def forward(inputs)
      validate_inputs!(inputs)
      head_outputs = @weights[:heads].map do |head|
        queries = project(inputs, head[:q])
        keys = project(inputs, head[:k])
        values = project(inputs, head[:v])

        inputs.each_index.map do |i|
          scores = (0..i).map { |j| dot(queries[i], keys[j]) / Math.sqrt(@head_dim) }
          probabilities = softmax(scores)
          context = Array.new(@head_dim, 0.0)
          probabilities.each_with_index do |probability, j|
            @head_dim.times { |d| context[d] += probability * values[j][d] }
          end
          context
        end
      end

      concatenated = inputs.each_index.map do |i|
        head_outputs.flat_map { |head_output| head_output[i] }
      end
      project(concatenated, @weights[:output])
    end

    private

    def random_matrix(rows, columns, random, limit)
      Array.new(rows) { Array.new(columns) { random.rand * 2 * limit - limit } }
    end

    def validate_inputs!(inputs)
      valid = inputs.is_a?(Array) && !inputs.empty? && inputs.all? do |row|
        row.is_a?(Array) && row.length == @embedding_dim && row.all? { |value| value.is_a?(Numeric) }
      end
      raise ArgumentError, "inputs must be a non-empty array of numeric vectors with embedding_dim values" unless valid
    end

    def project(inputs, weights)
      inputs.map do |row|
        weights.transpose.map { |column| dot(row, column) }
      end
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
