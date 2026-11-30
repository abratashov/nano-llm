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
      @head_scale = Math.sqrt(@head_dim)
      random = Random.new(seed)
      limit = 1.0 / Math.sqrt(embedding_dim)
      @weights = {
        heads: Array.new(num_heads) do
          %i[q k v].to_h { |name| [name, random_matrix(embedding_dim, @head_dim, random, limit)] }
        end,
        output: random_matrix(embedding_dim, embedding_dim, random, limit)
      }
    end

    # Input and output are sequences of embedding_dim-sized vectors.
    # Causal masking prevents each position from attending to future positions.
    def forward(inputs)
      validate_inputs!(inputs)
      @cache = { inputs: deep_copy(inputs), heads: [] }
      head_outputs = @weights[:heads].each_with_index.map do |head, head_index|
        queries = project(inputs, head[:q])
        keys = project(inputs, head[:k])
        values = project(inputs, head[:v])
        probabilities = []
        contexts = []

        outputs = inputs.each_index.map do |i|
          scores = (0..i).map { |j| dot(queries[i], keys[j]) / @head_scale }
          probs = softmax(scores)
          context = Array.new(@head_dim, 0.0)
          probs.each_with_index do |probability, j|
            @head_dim.times { |d| context[d] += probability * values[j][d] }
          end
          probabilities << probs
          contexts << context
          context
        end
        @cache[:heads] << { queries: queries, keys: keys, values: values,
                            probabilities: probabilities, contexts: contexts }
        outputs
      end

      concatenated = inputs.each_index.map { |i| head_outputs.flat_map { |output| output[i] } }
      @cache[:concatenated] = concatenated
      project(concatenated, @weights[:output])
    end

    # Returns input gradients and gradients for every head projection and the output projection.
    # Requires forward(inputs) immediately beforehand.
    def backward(inputs, output_gradient)
      validate_inputs!(inputs)
      validate_gradient!(output_gradient, inputs.length)
      unless @cache && @cache[:inputs] == inputs
        raise ArgumentError, "backward requires a preceding forward call with the same inputs"
      end

      dim = @embedding_dim
      head_dim = @head_dim
      weight_gradients = {
        heads: Array.new(@num_heads) { { q: zero_matrix(dim, head_dim),
                                         k: zero_matrix(dim, head_dim),
                                         v: zero_matrix(dim, head_dim) } },
        output: zero_matrix(dim, dim)
      }
      concatenated_gradient = Array.new(inputs.length) { Array.new(dim, 0.0) }
      output_weight_columns = @weights[:output]
      output_gradient.each_with_index do |upstream, i|
        add_outer_product!(weight_gradients[:output], @cache[:concatenated][i], upstream)
        concatenated_gradient[i] = multiply_vector_with_columns(upstream, output_weight_columns)
      end

      input_gradient = Array.new(inputs.length) { Array.new(dim, 0.0) }
      @num_heads.times do |h|
        cache = @cache[:heads][h]
        head_weight_columns = @weights[:heads][h]
        query_gradient = Array.new(inputs.length) { Array.new(head_dim, 0.0) }
        key_gradient = Array.new(inputs.length) { Array.new(head_dim, 0.0) }
        value_gradient = Array.new(inputs.length) { Array.new(head_dim, 0.0) }

        inputs.each_index do |i|
          upstream = concatenated_gradient[i].slice(h * head_dim, head_dim)
          probabilities = cache[:probabilities][i]
          probability_gradient = probabilities.each_index.map do |j|
            dot(upstream, cache[:values][j])
          end
          weighted_sum = probabilities.each_index.sum { |j| probabilities[j] * probability_gradient[j] }
          probabilities.each_with_index do |probability, j|
            score_gradient = probability * (probability_gradient[j] - weighted_sum)
            head_dim.times do |d|
              value_gradient[j][d] += probability * upstream[d]
              query_gradient[i][d] += score_gradient * cache[:keys][j][d] / @head_scale
              key_gradient[j][d] += score_gradient * cache[:queries][i][d] / @head_scale
            end
          end
        end

        %i[q k v].each do |name|
          projected_gradient = { q: query_gradient, k: key_gradient, v: value_gradient }[name]
          inputs.each_with_index do |row, i|
            add_outer_product!(weight_gradients[:heads][h][name], row, projected_gradient[i])
            contribution = multiply_vector_with_columns(projected_gradient[i], head_weight_columns[name])
            dim.times { |d| input_gradient[i][d] += contribution[d] }
          end
        end
      end

      { input_gradient: input_gradient, weight_gradients: weight_gradients }
    end

    private

    def random_matrix(rows, columns, random, limit)
      Array.new(rows) { Array.new(columns) { random.rand * 2 * limit - limit } }
    end

    def validate_inputs!(inputs)
      valid = inputs.is_a?(Array) && !inputs.empty? && inputs.all? do |row|
        row.is_a?(Array) && row.length == @embedding_dim && row.all? { |value| value.is_a?(Numeric) && value.finite? }
      end
      raise ArgumentError, "inputs must be a non-empty array of finite numeric vectors with embedding_dim values" unless valid
    end

    def validate_gradient!(gradient, length)
      valid = gradient.is_a?(Array) && gradient.length == length && gradient.all? do |row|
        row.is_a?(Array) && row.length == @embedding_dim && row.all? { |value| value.is_a?(Numeric) && value.finite? }
      end
      raise ArgumentError, "output_gradient must match the input sequence shape" unless valid
    end

    def deep_copy(value) = value.map(&:dup)
    def zero_matrix(rows, columns) = Array.new(rows) { Array.new(columns, 0.0) }

    def add_outer_product!(target, left, right)
      left.each_index { |i| right.each_index { |j| target[i][j] += left[i] * right[j] } }
    end

    def project(inputs, weights)
      transposed_weights = weights.transpose
      inputs.map { |row| multiply_vector_with_columns(row, transposed_weights) }
    end

    def multiply_vector_with_columns(vector, columns)
      columns.map { |column| dot(vector, column) }
    end

    def dot(a, b) = a.each_index.sum { |i| a[i] * b[i] }

    def softmax(values)
      max = values.max
      exponents = values.map { |value| Math.exp(value - max) }
      total = exponents.sum
      exponents.map { |value| value / total }
    end
  end
end
