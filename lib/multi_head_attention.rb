# frozen_string_literal: true

module NanoLLM
  module MultiHeadAttentionMath
    private

    def random_matrix(rows, columns, random, limit)
      Array.new(rows) { Array.new(columns) { (random.rand * 2 * limit) - limit } }
    end

    def dot(vector_a, vector_b)
      vector_a.each_index.sum { |index| vector_a[index] * vector_b[index] }
    end

    def multiply_vector_with_columns(vector, columns)
      columns.map { |column| dot(vector, column) }
    end

    def deep_copy(value)
      value.map(&:dup)
    end
  end

  module MultiHeadAttentionValidation
    private

    def validate_backward_cache!(inputs)
      return if @cache && @cache[:inputs] == inputs

      raise ArgumentError, 'backward requires a preceding forward call with the same inputs'
    end

    def validate_inputs!(inputs)
      valid = inputs.is_a?(Array) && !inputs.empty? && inputs.all? { |row| valid_input_row?(row) }
      return if valid

      raise ArgumentError, 'inputs must be a non-empty array of finite numeric vectors with embedding_dim values'
    end

    def valid_input_row?(row)
      row.is_a?(Array) && row.length == @embedding_dim &&
        row.all? { |value| value.is_a?(Numeric) && value.finite? }
    end

    def validate_gradient!(gradient, length)
      valid = gradient.is_a?(Array) && gradient.length == length && gradient.all? { |row| valid_input_row?(row) }
      raise ArgumentError, 'output_gradient must match the input sequence shape' unless valid
    end
  end

  module MultiHeadAttentionGradientMath
    private

    def attention_probability_gradient(probabilities, values, upstream)
      probabilities.each_index.map { |index| dot(upstream, values[index]) }
    end

    def weighted_probability_gradient(probabilities, gradients)
      probabilities.each_index.sum { |index| probabilities[index] * gradients[index] }
    end

    def zero_matrix(rows, columns)
      Array.new(rows) { Array.new(columns, 0.0) }
    end

    def add_outer_product!(target, left, right)
      left.each_index { |i| right.each_index { |j| target[i][j] += left[i] * right[j] } }
    end
  end

  module MultiHeadAttentionBackward
    private

    def backward_gradients(output_gradient)
      weight_gradients = empty_weight_gradients
      concatenated_gradient = output_projection_gradient(weight_gradients, output_gradient)
      input_gradient = Array.new(output_gradient.length) { Array.new(@embedding_dim, 0.0) }
      @num_heads.times do |head_index|
        accumulate_head_gradient(head_index, concatenated_gradient, input_gradient, weight_gradients)
      end
      { input_gradient: input_gradient, weight_gradients: weight_gradients }
    end

    def empty_weight_gradients
      {
        heads: Array.new(@num_heads) do
          { q: zero_matrix(@embedding_dim, @head_dim),
            k: zero_matrix(@embedding_dim, @head_dim),
            v: zero_matrix(@embedding_dim, @head_dim) }
        end,
        output: zero_matrix(@embedding_dim, @embedding_dim)
      }
    end

    def output_projection_gradient(weight_gradients, output_gradient)
      Array.new(output_gradient.length) do |index|
        upstream = output_gradient[index]
        add_outer_product!(weight_gradients[:output], @cache[:concatenated][index], upstream)
        multiply_vector_with_columns(upstream, @weights[:output])
      end
    end

    def accumulate_head_gradient(head_index, concatenated_gradient, input_gradient, weight_gradients)
      cache = @cache[:heads][head_index]
      query_gradient, key_gradient, value_gradient = attention_gradients(cache, concatenated_gradient, head_index)
      projection_gradients = { q: query_gradient, k: key_gradient, v: value_gradient }
      accumulate_projection_gradients(head_index, projection_gradients, input_gradient, weight_gradients)
    end

    def attention_gradients(cache, concatenated_gradient, head_index)
      gradients = %i[query key value].to_h do |name|
        [name, Array.new(concatenated_gradient.length) { Array.new(@head_dim, 0.0) }]
      end
      concatenated_gradient.each_index do |position|
        position_attention_gradients(cache, concatenated_gradient, head_index, position, gradients)
      end
      gradients.values
    end

    def position_attention_gradients(cache, concatenated_gradient, head_index, position, gradients)
      upstream = concatenated_gradient[position].slice(head_index * @head_dim, @head_dim)
      probabilities = cache[:probabilities][position]
      probability_gradient = attention_probability_gradient(probabilities, cache[:values], upstream)
      weighted_sum = weighted_probability_gradient(probabilities, probability_gradient)
      state = { position: position, upstream: upstream, gradients: gradients }
      accumulate_attention_position(cache, probabilities, probability_gradient, weighted_sum, state)
    end

    def accumulate_attention_position(cache, probabilities, probability_gradient, weighted_sum, state)
      probabilities.each_with_index do |probability, index|
        score_gradient = probability * (probability_gradient[index] - weighted_sum)
        accumulate_value_gradient(state, index, probability)
        accumulate_query_gradient(cache, state, index, score_gradient)
        accumulate_key_gradient(cache, state, index, score_gradient)
      end
    end

    def accumulate_value_gradient(state, index, probability)
      @head_dim.times do |dimension|
        state[:gradients][:value][index][dimension] += probability * state[:upstream][dimension]
      end
    end

    def accumulate_query_gradient(cache, state, index, score_gradient)
      @head_dim.times do |dimension|
        state[:gradients][:query][state[:position]][dimension] +=
          score_gradient * cache[:keys][index][dimension] / @head_scale
      end
    end

    def accumulate_key_gradient(cache, state, index, score_gradient)
      @head_dim.times do |dimension|
        state[:gradients][:key][index][dimension] +=
          score_gradient * cache[:queries][state[:position]][dimension] / @head_scale
      end
    end

    def accumulate_projection_gradients(head_index, projected_gradients, input_gradient, weight_gradients)
      %i[q k v].each do |name|
        accumulate_one_projection_gradient(head_index, name, projected_gradients[name], input_gradient,
                                           weight_gradients)
      end
    end

    def accumulate_one_projection_gradient(head_index, name, projected, input_gradient, weight_gradients)
      state = {
        input_gradient: input_gradient,
        weight_gradient: weight_gradients[:heads][head_index][name],
        weights: @weights[:heads][head_index][name]
      }
      @cache[:inputs].each_with_index do |row, position|
        accumulate_projection_row(row, projected[position], state, position)
      end
    end

    def accumulate_projection_row(row, projected, state, position)
      add_outer_product!(state[:weight_gradient], row, projected)
      contribution = multiply_vector_with_columns(projected, state[:weights])
      @embedding_dim.times do |dimension|
        state[:input_gradient][position][dimension] += contribution[dimension]
      end
    end
  end

  class MultiHeadAttention
    include MultiHeadAttentionMath
    include MultiHeadAttentionGradientMath
    include MultiHeadAttentionValidation
    include MultiHeadAttentionBackward

    attr_reader :weights, :embedding_dim, :num_heads, :head_dim

    def initialize(embedding_dim:, num_heads:, seed: 42)
      validate_dimensions!(embedding_dim, num_heads)
      @embedding_dim = embedding_dim
      @num_heads = num_heads
      @head_dim = embedding_dim / num_heads
      @head_scale = Math.sqrt(@head_dim)
      initialize_weights(seed)
    end

    # Input and output are sequences of embedding_dim-sized vectors.
    # Causal masking prevents each position from attending to future positions.
    def forward(inputs)
      validate_inputs!(inputs)
      @cache = { inputs: deep_copy(inputs), heads: [] }
      head_outputs = @weights[:heads].map { |head| forward_head(inputs, head) }
      concatenated = inputs.each_index.map { |i| head_outputs.flat_map { |output| output[i] } }
      @cache[:concatenated] = concatenated
      project(concatenated, @weights[:output])
    end

    # Returns input gradients and gradients for every head projection and the output projection.
    # Requires forward(inputs) immediately beforehand.
    def backward(inputs, output_gradient)
      validate_inputs!(inputs)
      validate_gradient!(output_gradient, inputs.length)
      validate_backward_cache!(inputs)
      backward_gradients(output_gradient)
    end

    private

    def validate_dimensions!(embedding_dim, num_heads)
      validate_embedding_dim!(embedding_dim)
      validate_head_count!(num_heads)
      raise ArgumentError, 'embedding_dim must be divisible by num_heads' unless (embedding_dim % num_heads).zero?
    end

    def validate_embedding_dim!(embedding_dim)
      return if embedding_dim.is_a?(Integer) && embedding_dim.positive?

      raise ArgumentError, 'embedding_dim must be a positive integer'
    end

    def validate_head_count!(num_heads)
      return if num_heads.is_a?(Integer) && num_heads.positive?

      raise ArgumentError, 'num_heads must be a positive integer'
    end

    def initialize_weights(seed)
      random = Random.new(seed)
      limit = 1.0 / Math.sqrt(@embedding_dim)
      @weights = {
        heads: Array.new(@num_heads) do
          %i[q k v].to_h { |name| [name, random_matrix(@embedding_dim, @head_dim, random, limit)] }
        end,
        output: random_matrix(@embedding_dim, @embedding_dim, random, limit)
      }
    end

    def forward_head(inputs, head)
      queries, keys, values = %i[q k v].map { |name| project(inputs, head[name]) }
      outputs, probabilities, contexts = head_outputs(inputs, queries, keys, values)
      cache_head(queries, keys, values, probabilities, contexts)
      outputs
    end

    def head_outputs(inputs, queries, keys, values)
      state = { queries: queries, keys: keys, values: values, probabilities: [], contexts: [] }
      outputs = inputs.each_index.map { |position| cache_head_context(position, state) }
      [outputs, state[:probabilities], state[:contexts]]
    end

    def cache_head_context(position, state)
      context = head_context(position, state[:queries], state[:keys], state[:values])
      state[:probabilities] << context[:probabilities]
      state[:contexts] << context[:values]
      context[:values]
    end

    def cache_head(queries, keys, values, probabilities, contexts)
      @cache[:heads] << {
        queries: queries, keys: keys, values: values, probabilities: probabilities, contexts: contexts
      }
    end

    def head_context(position, queries, keys, values)
      probabilities = softmax((0..position).map { |index| dot(queries[position], keys[index]) / @head_scale })
      { probabilities: probabilities, values: weighted_head_context(probabilities, values) }
    end

    def weighted_head_context(probabilities, values)
      context = Array.new(@head_dim, 0.0)
      probabilities.each_with_index do |probability, index|
        @head_dim.times { |dimension| context[dimension] += probability * values[index][dimension] }
      end
      context
    end

    def project(inputs, weights)
      transposed_weights = weights.transpose
      inputs.map { |row| multiply_vector_with_columns(row, transposed_weights) }
    end

    def softmax(values)
      max = values.max
      exponents = values.map { |value| Math.exp(value - max) }
      total = exponents.sum
      exponents.map { |value| value / total }
    end
  end
end
