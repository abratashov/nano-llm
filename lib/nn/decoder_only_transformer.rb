# frozen_string_literal: true

require_relative 'layer_norm'
require_relative 'linear'

module NanoLLM
  module DecoderParameterTree
    private

    def validate_parameter_tree!(target, source, path = 'parameters')
      case target
      when Array then validate_parameter_array!(target, source, path)
      when Hash then validate_parameter_hash!(target, source, path)
      else validate_parameter_leaf!(source, path)
      end
    end

    def validate_parameter_array!(target, source, path)
      valid = source.is_a?(Array) && target.length == source.length
      raise ArgumentError, "parameter shape mismatch at #{path}" unless valid

      target.each_index { |index| validate_parameter_tree!(target[index], source[index], "#{path}[#{index}]") }
    end

    def validate_parameter_hash!(target, source, path)
      valid = source.is_a?(Hash) && target.keys.sort_by(&:to_s) == source.keys.sort_by(&:to_s)
      raise ArgumentError, "parameter keys mismatch at #{path}" unless valid

      target.each { |key, value| validate_parameter_tree!(value, source[key], "#{path}[#{key}]") }
    end

    def validate_parameter_leaf!(source, path)
      return if source.is_a?(Numeric) && source.finite?

      raise ArgumentError, "invalid parameter value at #{path}"
    end

    def copy_parameter_tree!(target, source)
      copy_parameter_children!(target, source)
      replace_parameter_leaves!(target, source)
    end

    def copy_parameter_children!(target, source)
      case target
      when Array then target.each_index { |index| copy_parameter_tree!(target[index], source[index]) }
      when Hash then target.each_key { |key| copy_parameter_tree!(target[key], source[key]) }
      end
    end

    def replace_parameter_leaves!(target, source)
      if target.is_a?(Array) && target.all?(Numeric)
        target.replace(source.map(&:to_f))
      elsif target.is_a?(Hash)
        target.each_key { |key| target[key] = source[key].to_f if target[key].is_a?(Numeric) }
      end
    end
  end

  module DecoderInputValidation
    private

    def validate_token_ids!(ids)
      valid = ids.is_a?(Array) && !ids.empty? && ids.all? do |id|
        id.is_a?(Integer) && id >= 0 && id < @vocab_size
      end
      return if valid

      raise ArgumentError, 'token_ids must be a non-empty array of IDs within vocabulary range'
    end

    def validate_vector!(vector, name)
      valid = vector.is_a?(Array) && vector.length == @embedding_dim &&
              vector.all? { |value| value.is_a?(Numeric) && value.finite? }
      return if valid

      raise ArgumentError, "#{name} must return a finite vector of dimension #{@embedding_dim}"
    end

    def validate_sequence!(sequence, length, name)
      valid = sequence.is_a?(Array) && sequence.length == length &&
              sequence.all? { |row| valid_input_vector?(row) }
      return if valid

      raise ArgumentError, "#{name} must return shape [#{length}, #{@embedding_dim}]"
    end

    def valid_input_vector?(vector)
      vector.is_a?(Array) && vector.length == @embedding_dim &&
        vector.all? { |value| value.is_a?(Numeric) && value.finite? }
    end
  end

  module DecoderArchitectureSummary
    def parameter_count
      count_numeric_leaves(parameters)
    end

    def architecture_summary
      {
        type: 'decoder_only_transformer',
        vocab_size: @vocab_size,
        embedding_dim: @embedding_dim,
        num_layers: @blocks.length,
        parameter_count: parameter_count
      }
    end

    private

    def count_numeric_leaves(value)
      case value
      when Array then value.sum { |item| count_numeric_leaves(item) }
      when Hash then value.values.sum { |item| count_numeric_leaves(item) }
      when Numeric then 1
      else 0
      end
    end
  end

  module DecoderForwardOperations
    private

    def initialize_output_projection(seed)
      @final_norm = LayerNorm.new(dim: embedding_dim)
      @output_projection = projection_layer(projection_weights(seed))
    end

    def projection_weights(seed)
      random = Random.new(seed)
      scale = Math.sqrt(6.0 / (embedding_dim + vocab_size))
      Array.new(embedding_dim) { Array.new(vocab_size) { (random.rand * 2 * scale) - scale } }
    end

    def projection_layer(weights)
      Linear.new(
        input_dim: embedding_dim,
        output_dim: vocab_size,
        weights: weights,
        bias: Array.new(vocab_size, 0.0)
      )
    end

    def embed_tokens(token_ids)
      token_ids.each_with_index.map { |id, position| embedded_position(id, position) }
    end

    def embedded_position(token_id, position)
      token_vector = @embedding.lookup(token_id)
      position_vector = @positional_encoding.at(position)
      validate_vector!(token_vector, 'embedding')
      validate_vector!(position_vector, 'positional encoding')
      token_vector.each_with_index.map { |value, index| value + position_vector[index] }
    end

    def forward_blocks(vectors, sequence_length)
      @block_inputs = []
      @blocks.each do |block|
        @block_inputs << vectors.map(&:dup)
        vectors = block.forward(vectors)
        validate_sequence!(vectors, sequence_length, 'transformer block')
      end
      vectors
    end

    def cache_final_states(vectors, token_ids)
      @pre_final_norm = vectors.map(&:dup)
      @final_hidden_states = @final_norm.forward(vectors)
      @last_token_ids = token_ids.dup
    end
  end

  module DecoderBackwardOperations
    private

    def backward_supported?
      trainable_blocks = @blocks.all? do |block|
        %i[backward attention feed_forward norm1 norm2].all? { |method| block.respond_to?(method) }
      end
      @embedding.respond_to?(:weights) && trainable_blocks
    end

    def backward_blocks(upstream)
      gradients = Array.new(@blocks.length)
      (@blocks.length - 1).downto(0) do |index|
        gradients[index] = @blocks[index].backward(@block_inputs[index], upstream)
        upstream = gradients[index][:input_gradient]
      end
      [gradients, upstream]
    end

    def embedding_gradients(upstream)
      gradients = Array.new(@vocab_size) { Array.new(@embedding_dim, 0.0) }
      @last_token_ids.each_with_index do |token_id, position|
        @embedding_dim.times { |dimension| gradients[token_id][dimension] += upstream[position][dimension] }
      end
      gradients
    end

    def assemble_gradients(embedding_gradient, projection, final_norm, blocks)
      {
        embedding: embedding_gradient,
        output_projection: { weights: projection[:weight_gradient], bias: projection[:bias_gradient] },
        final_norm: { gamma: final_norm[:gamma_gradient], beta: final_norm[:beta_gradient] },
        blocks: blocks.map { |gradient| block_gradient_tree(gradient) }
      }
    end

    def block_gradient_tree(gradient)
      {
        attention: gradient[:attention_gradients][:weight_gradients],
        feed_forward: feed_forward_gradient_tree(gradient[:feed_forward_gradients]),
        norm1: normalization_gradient_tree(gradient[:norm1_gradients]),
        norm2: normalization_gradient_tree(gradient[:norm2_gradients])
      }
    end

    def normalization_gradient_tree(gradient)
      { gamma: gradient[:gamma_gradient], beta: gradient[:beta_gradient] }
    end

    def feed_forward_gradient_tree(gradient)
      {
        weights_input: gradient[:weights_input_gradient],
        bias_hidden: gradient[:bias_hidden_gradient],
        weights_output: gradient[:weights_output_gradient],
        bias_output: gradient[:bias_output_gradient]
      }
    end
  end

  module DecoderTrainableParameterOperations
    private

    def validate_trainable_parameters!
      block_methods = %i[attention feed_forward norm1 norm2]
      valid_blocks = @blocks.all? { |block| block_methods.all? { |method| block.respond_to?(method) } }
      return if @embedding.respond_to?(:weights) && valid_blocks

      raise ArgumentError,
            'full trainable parameters require an embedding with weights and trainable Transformer blocks'
    end

    def block_parameters(block)
      {
        attention: block.attention.weights,
        feed_forward: feed_forward_parameters(block.feed_forward),
        norm1: { gamma: block.norm1.gamma, beta: block.norm1.beta },
        norm2: { gamma: block.norm2.gamma, beta: block.norm2.beta }
      }
    end

    def feed_forward_parameters(feed_forward)
      {
        weights_input: feed_forward.weights_input,
        bias_hidden: feed_forward.bias_hidden,
        weights_output: feed_forward.weights_output,
        bias_output: feed_forward.bias_output
      }
    end
  end

  module DecoderInitializationValidation
    private

    def validate_initialization_options!(options)
      validate_option_keys!(options)
      validate_dimensions!(options.fetch(:vocab_size), options.fetch(:embedding_dim))
      validate_embedding!(options.fetch(:embedding))
      validate_positional_encoding!(options.fetch(:positional_encoding))
      validate_blocks!(options.fetch(:blocks))
    end

    def validate_option_keys!(options)
      required = %i[vocab_size embedding_dim embedding positional_encoding blocks]
      missing = required - options.keys
      unknown = options.keys - (required + [:seed])
      raise ArgumentError, "missing keywords: #{missing.join(', ')}" unless missing.empty?
      raise ArgumentError, "unknown keywords: #{unknown.join(', ')}" unless unknown.empty?
    end

    def validate_dimensions!(vocab_size, embedding_dim)
      valid = [vocab_size, embedding_dim].all? { |value| value.is_a?(Integer) && value.positive? }
      raise ArgumentError, 'vocab_size and embedding_dim must be positive integers' unless valid
    end

    def validate_embedding!(embedding)
      raise ArgumentError, 'embedding must respond to lookup' unless embedding.respond_to?(:lookup)
    end

    def validate_positional_encoding!(positional_encoding)
      return if positional_encoding.respond_to?(:at)

      raise ArgumentError, 'positional_encoding must respond to at'
    end

    def validate_blocks!(blocks)
      valid = blocks.is_a?(Array) && !blocks.empty? && blocks.all? { |block| block.respond_to?(:forward) }
      return if valid

      raise ArgumentError, 'blocks must be a non-empty array of forward components'
    end
  end

  class DecoderOnlyTransformer
    include DecoderParameterTree
    include DecoderInputValidation
    include DecoderArchitectureSummary
    include DecoderForwardOperations
    include DecoderBackwardOperations
    include DecoderTrainableParameterOperations
    include DecoderInitializationValidation

    attr_reader :vocab_size, :embedding_dim, :blocks, :output_projection

    def initialize(**options)
      validate_initialization_options!(options)
      @vocab_size, @embedding_dim, @embedding, @positional_encoding, @blocks =
        options.values_at(:vocab_size, :embedding_dim, :embedding, :positional_encoding, :blocks)
      initialize_output_projection(options.fetch(:seed, 42))
    end

    def forward(token_ids)
      validate_token_ids!(token_ids)
      vectors = embed_tokens(token_ids)
      vectors = forward_blocks(vectors, token_ids.length)
      cache_final_states(vectors, token_ids)
      @output_projection.forward(@final_hidden_states)
    end

    # Full gradient path: vocabulary projection -> final norm -> blocks -> embeddings.
    def backward(logit_gradient)
      raise ArgumentError, 'forward must be called before backward' unless @last_token_ids

      projection = @output_projection.backward(@final_hidden_states, logit_gradient)
      return projection unless backward_supported?

      final_norm = @final_norm.backward(@pre_final_norm, projection[:input_gradient])
      gradients, upstream = backward_blocks(final_norm[:input_gradient])
      embedding_gradient = embedding_gradients(upstream)
      assemble_gradients(embedding_gradient, projection, final_norm, gradients)
    end

    # Returns references to trainable arrays; SGD updates these arrays in place.
    def parameters
      validate_trainable_parameters!
      {
        embedding: @embedding.weights,
        output_projection: { weights: @output_projection.weights, bias: @output_projection.bias },
        final_norm: { gamma: @final_norm.gamma, beta: @final_norm.beta },
        blocks: @blocks.map { |block| block_parameters(block) }
      }
    end

    # Restore trainable parameters from a compatible parameter tree in place.
    def load_parameters!(source)
      target = parameters
      validate_parameter_tree!(target, source)
      copy_parameter_tree!(target, source)
      self
    end
  end
end
