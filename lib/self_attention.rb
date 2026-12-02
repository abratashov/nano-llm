# frozen_string_literal: true

module NanoLLM
  module SelfAttentionBackward
    private

    def backward_gradients(output_gradient)
      gradients = empty_weight_gradients
      input_gradient = Array.new(output_gradient.length) { Array.new(@embedding_dim, 0.0) }
      attention_gradients = attention_gradient_buffers(output_gradient.length)
      accumulate_output_gradients(output_gradient, gradients, attention_gradients)
      accumulate_projection_gradients(attention_gradients, input_gradient, gradients)
      { input_gradient: input_gradient, weight_gradients: gradients }
    end

    def empty_weight_gradients
      %i[q k v o].to_h { |name| [name, zero_matrix(@embedding_dim, @embedding_dim)] }
    end

    def attention_gradient_buffers(length)
      %i[query key value].to_h do |name|
        [name, Array.new(length) { Array.new(@embedding_dim, 0.0) }]
      end
    end

    def accumulate_output_gradients(output_gradient, gradients, attention_gradients)
      output_gradient.each_with_index do |upstream, position|
        context = @cache[:contexts][position]
        add_outer_product!(gradients[:o], context, upstream)
        context_gradient = multiply_vector(upstream, @weights[:o].transpose)
        accumulate_position_attention_gradients(position, context_gradient, attention_gradients)
      end
    end

    def accumulate_position_attention_gradients(position, context_gradient, gradients)
      probabilities = @cache[:probabilities][position]
      probability_gradient = probabilities.each_index.map { |index| dot(context_gradient, @cache[:values][index]) }
      weighted_sum = weighted_probability_gradient(probabilities, probability_gradient)
      state = attention_position_state(position, context_gradient, gradients)
      accumulate_attention_values(probabilities, probability_gradient, weighted_sum, state)
    end

    def attention_position_state(position, context_gradient, gradients)
      {
        position: position,
        context_gradient: context_gradient,
        gradients: gradients,
        queries: @cache[:queries],
        keys: @cache[:keys]
      }
    end

    def weighted_probability_gradient(probabilities, gradients)
      probabilities.each_index.sum { |index| probabilities[index] * gradients[index] }
    end

    def accumulate_attention_values(probabilities, probability_gradient, weighted_sum, state)
      probabilities.each_with_index do |probability, index|
        score_gradient = probability * (probability_gradient[index] - weighted_sum)
        accumulate_attention_value(index, probability, score_gradient, state)
      end
    end

    def accumulate_attention_value(index, probability, score_gradient, state)
      update_value_gradient(index, probability, state)
      update_query_gradient(index, score_gradient, state)
      update_key_gradient(index, score_gradient, state)
    end

    def update_value_gradient(index, probability, state)
      add_scaled_vector!(state[:gradients][:value][index], state[:context_gradient], probability)
    end

    def update_query_gradient(index, score_gradient, state)
      target = state[:gradients][:query][state[:position]]
      add_scaled_vector!(target, state[:keys][index], score_gradient / @attention_scale)
    end

    def update_key_gradient(index, score_gradient, state)
      target = state[:gradients][:key][index]
      add_scaled_vector!(target, state[:queries][state[:position]], score_gradient / @attention_scale)
    end

    def add_scaled_vector!(target, source, scale)
      target.each_index { |dimension| target[dimension] += scale * source[dimension] }
    end

    def accumulate_projection_gradients(attention_gradients, input_gradient, gradients)
      { q: :query, k: :key, v: :value }.each do |name, key|
        projected = attention_gradients[key]
        accumulate_one_projection_gradient(name, projected, input_gradient, gradients)
      end
    end

    def accumulate_one_projection_gradient(name, projected, input_gradient, gradients)
      @cache[:inputs].each_with_index do |row, position|
        add_outer_product!(gradients[name], row, projected[position])
        contribution = multiply_vector(projected[position], @weights[name].transpose)
        @embedding_dim.times { |dimension| input_gradient[position][dimension] += contribution[dimension] }
      end
    end

    def zero_matrix(rows, columns)
      Array.new(rows) { Array.new(columns, 0.0) }
    end

    def add_outer_product!(target, left, right)
      left.each_index do |i|
        right.each_index { |j| target[i][j] += left[i] * right[j] }
      end
    end
  end

  class SelfAttention
    include SelfAttentionBackward

    attr_reader :weights

    def initialize(embedding_dim:, seed: 42)
      validate_embedding_dim!(embedding_dim)
      @embedding_dim = embedding_dim
      @attention_scale = Math.sqrt(embedding_dim)
      initialize_weights(seed)
    end

    # Input: sequence of vectors. Output: context-aware vectors of the same shape.
    def forward(inputs)
      validate_inputs!(inputs)
      queries = project(inputs, @weights[:q])
      keys = project(inputs, @weights[:k])
      values = project(inputs, @weights[:v])
      @cache = { inputs: deep_copy(inputs), queries: queries, keys: keys, values: values,
                 probabilities: [], contexts: [] }
      inputs.each_index.map { |position| forward_position(position, queries, keys, values) }
    end

    # Computes gradients for inputs and all four projection matrices.
    # Call forward with the same inputs before calling backward.
    def backward(inputs, output_gradient)
      validate_inputs!(inputs)
      validate_gradient!(output_gradient, inputs.length)
      validate_backward_cache!(inputs)
      backward_gradients(output_gradient)
    end

    private

    def validate_embedding_dim!(embedding_dim)
      return if embedding_dim.is_a?(Integer) && embedding_dim.positive?

      raise ArgumentError, 'embedding_dim must be a positive integer'
    end

    def initialize_weights(seed)
      random = Random.new(seed)
      limit = 1.0 / Math.sqrt(@embedding_dim)
      @weights = %i[q k v o].to_h do |name|
        [name, Array.new(@embedding_dim) { Array.new(@embedding_dim) { (random.rand * 2 * limit) - limit } }]
      end
    end

    def forward_position(position, queries, keys, values)
      probabilities = softmax((0..position).map { |index| dot(queries[position], keys[index]) / @attention_scale })
      context = weighted_context(probabilities, values)
      @cache[:probabilities] << probabilities
      @cache[:contexts] << context
      multiply_vector(context, @weights[:o])
    end

    def weighted_context(probabilities, values)
      context = Array.new(@embedding_dim, 0.0)
      probabilities.each_with_index do |probability, index|
        @embedding_dim.times { |dimension| context[dimension] += probability * values[index][dimension] }
      end
      context
    end

    def validate_backward_cache!(inputs)
      return if @cache && @cache[:inputs] == inputs

      raise ArgumentError, 'backward requires a preceding forward call with the same inputs'
    end

    def validate_gradient!(gradient, length)
      valid = gradient.is_a?(Array) && gradient.length == length && gradient.all? { |row| valid_gradient_row?(row) }
      raise ArgumentError, 'output_gradient must match the input sequence shape' unless valid
    end

    def valid_gradient_row?(row)
      row.is_a?(Array) && row.length == @embedding_dim &&
        row.all? { |value| value.is_a?(Numeric) && value.finite? }
    end

    def deep_copy(value)
      value.map(&:dup)
    end

    def validate_inputs!(inputs)
      valid = inputs.is_a?(Array) && !inputs.empty? && inputs.all? { |row| valid_input_row?(row) }
      raise ArgumentError, 'inputs must be a non-empty array of numeric vectors with embedding_dim values' unless valid
    end

    def valid_input_row?(row)
      row.is_a?(Array) && row.length == @embedding_dim && row.all?(Numeric)
    end

    def project(inputs, weight)
      inputs.map { |row| multiply_vector(row, weight) }
    end

    def multiply_vector(vector, matrix)
      matrix.transpose.map { |column| dot(vector, column) }
    end

    def dot(vector_a, vector_b)
      vector_a.each_index.sum { |index| vector_a[index] * vector_b[index] }
    end

    def softmax(values)
      max = values.max
      exponents = values.map { |value| Math.exp(value - max) }
      total = exponents.sum
      exponents.map { |value| value / total }
    end
  end
end
