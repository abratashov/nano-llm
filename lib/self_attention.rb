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

      @cache = { inputs: deep_copy(inputs), queries: queries, keys: keys, values: values,
                 probabilities: [], contexts: [] }
      inputs.each_index.map do |i|
        scores = (0..i).map { |j| dot(queries[i], keys[j]) / Math.sqrt(@embedding_dim) }
        probabilities = softmax(scores)
        context = Array.new(@embedding_dim, 0.0)
        probabilities.each_with_index do |probability, j|
          @embedding_dim.times { |d| context[d] += probability * values[j][d] }
        end
        @cache[:probabilities] << probabilities
        @cache[:contexts] << context
        multiply_vector(context, @weights[:o])
      end
    end

    # Computes gradients for inputs and all four projection matrices.
    # Call forward with the same inputs before calling backward.
    def backward(inputs, output_gradient)
      validate_inputs!(inputs)
      validate_gradient!(output_gradient, inputs.length)
      unless @cache && @cache[:inputs] == inputs
        raise ArgumentError, "backward requires a preceding forward call with the same inputs"
      end

      dim = @embedding_dim
      scale = Math.sqrt(dim)
      gradients = %i[q k v o].to_h { |name| [name, zero_matrix(dim, dim)] }
      input_gradient = Array.new(inputs.length) { Array.new(dim, 0.0) }
      query_gradient = Array.new(inputs.length) { Array.new(dim, 0.0) }
      key_gradient = Array.new(inputs.length) { Array.new(dim, 0.0) }
      value_gradient = Array.new(inputs.length) { Array.new(dim, 0.0) }

      output_gradient.each_with_index do |upstream, i|
        context = @cache[:contexts][i]
        add_outer_product!(gradients[:o], context, upstream)
        context_gradient = multiply_vector(upstream, @weights[:o].transpose)
        probabilities = @cache[:probabilities][i]
        probability_gradient = probabilities.each_index.map do |j|
          dot(context_gradient, @cache[:values][j])
        end
        weighted_sum = probabilities.each_index.sum { |j| probabilities[j] * probability_gradient[j] }

        probabilities.each_with_index do |probability, j|
          score_gradient = probability * (probability_gradient[j] - weighted_sum)
          dim.times do |d|
            value_gradient[j][d] += probability * context_gradient[d]
            query_gradient[i][d] += score_gradient * @cache[:keys][j][d] / scale
            key_gradient[j][d] += score_gradient * @cache[:queries][i][d] / scale
          end
        end
      end

      %i[q k v].each do |name|
        projected_gradient = { q: query_gradient, k: key_gradient, v: value_gradient }[name]
        inputs.each_with_index do |row, i|
          add_outer_product!(gradients[name], row, projected_gradient[i])
          contribution = multiply_vector(projected_gradient[i], @weights[name].transpose)
          dim.times { |d| input_gradient[i][d] += contribution[d] }
        end
      end

      { input_gradient: input_gradient, weight_gradients: gradients }
    end

    private

    def validate_gradient!(gradient, length)
      valid = gradient.is_a?(Array) && gradient.length == length && gradient.all? do |row|
        row.is_a?(Array) && row.length == @embedding_dim && row.all? { |value| value.is_a?(Numeric) && value.finite? }
      end
      raise ArgumentError, "output_gradient must match the input sequence shape" unless valid
    end

    def zero_matrix(rows, columns)
      Array.new(rows) { Array.new(columns, 0.0) }
    end

    def add_outer_product!(target, left, right)
      left.each_index do |i|
        right.each_index { |j| target[i][j] += left[i] * right[j] }
      end
    end

    def deep_copy(value)
      value.map(&:dup)
    end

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
