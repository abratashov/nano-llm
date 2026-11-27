require_relative "layer_norm"
require_relative "linear"

module NanoLLM
  class DecoderOnlyTransformer
    attr_reader :vocab_size, :embedding_dim, :blocks, :output_projection

    def initialize(vocab_size:, embedding_dim:, embedding:, positional_encoding:, blocks:, seed: 42)
      unless [vocab_size, embedding_dim].all? { |n| n.is_a?(Integer) && n.positive? }
        raise ArgumentError, "vocab_size and embedding_dim must be positive integers"
      end
      raise ArgumentError, "embedding must respond to lookup" unless embedding.respond_to?(:lookup)
      raise ArgumentError, "positional_encoding must respond to at" unless positional_encoding.respond_to?(:at)
      raise ArgumentError, "blocks must be a non-empty array of forward components" unless blocks.is_a?(Array) && !blocks.empty? && blocks.all? { |b| b.respond_to?(:forward) }
      @vocab_size, @embedding_dim = vocab_size, embedding_dim
      @embedding, @positional_encoding, @blocks = embedding, positional_encoding, blocks
      @final_norm = LayerNorm.new(dim: embedding_dim)
      random = Random.new(seed)
      limit = Math.sqrt(6.0 / (embedding_dim + vocab_size))
      weights = Array.new(embedding_dim) { Array.new(vocab_size) { random.rand * 2 * limit - limit } }
      @output_projection = Linear.new(input_dim: embedding_dim, output_dim: vocab_size, weights: weights, bias: Array.new(vocab_size, 0.0))
    end

    # Counts trainable scalar parameters recursively, excluding non-trainable positional encodings.
    def parameter_count
      count_numeric_leaves(parameters)
    end

    def architecture_summary
      {
        type: "decoder_only_transformer",
        vocab_size: @vocab_size,
        embedding_dim: @embedding_dim,
        num_layers: @blocks.length,
        parameter_count: parameter_count
      }
    end

    def forward(token_ids)
      validate_token_ids!(token_ids)
      vectors = token_ids.each_with_index.map do |id, position|
        token_vector = @embedding.lookup(id)
        position_vector = @positional_encoding.at(position)
        validate_vector!(token_vector, "embedding")
        validate_vector!(position_vector, "positional encoding")
        token_vector.each_with_index.map { |value, i| value + position_vector[i] }
      end
      @block_inputs = []
      @blocks.each do |block|
        @block_inputs << vectors.map(&:dup)
        vectors = block.forward(vectors)
        validate_sequence!(vectors, token_ids.length, "transformer block")
      end
      @pre_final_norm = vectors.map(&:dup)
      @final_hidden_states = @final_norm.forward(vectors)
      @last_token_ids = token_ids.dup
      @output_projection.forward(@final_hidden_states)
    end

    # Full gradient path: vocabulary projection -> final norm -> blocks -> embeddings.
    def backward(logit_gradient)
      raise ArgumentError, "forward must be called before backward" unless @last_token_ids
      projection = @output_projection.backward(@final_hidden_states, logit_gradient)
      unless @embedding.respond_to?(:weights) && @blocks.all? { |block| block.respond_to?(:backward) && block.respond_to?(:attention) && block.respond_to?(:feed_forward) && block.respond_to?(:norm1) && block.respond_to?(:norm2) }
        return projection
      end

      final_norm = @final_norm.backward(@pre_final_norm, projection[:input_gradient])
      upstream = final_norm[:input_gradient]
      block_gradients = Array.new(@blocks.length)
      (@blocks.length - 1).downto(0) do |index|
        block_gradients[index] = @blocks[index].backward(@block_inputs[index], upstream)
        upstream = block_gradients[index][:input_gradient]
      end
      embedding_gradient = Array.new(@vocab_size) { Array.new(@embedding_dim, 0.0) }
      @last_token_ids.each_with_index do |token_id, position|
        @embedding_dim.times { |d| embedding_gradient[token_id][d] += upstream[position][d] }
      end
      {
        embedding: embedding_gradient,
        output_projection: { weights: projection[:weight_gradient], bias: projection[:bias_gradient] },
        final_norm: { gamma: final_norm[:gamma_gradient], beta: final_norm[:beta_gradient] },
        blocks: block_gradients.map do |gradient|
          {
            attention: gradient[:attention_gradients][:weight_gradients],
            feed_forward: { weights_input: gradient[:feed_forward_gradients][:weights_input_gradient], bias_hidden: gradient[:feed_forward_gradients][:bias_hidden_gradient], weights_output: gradient[:feed_forward_gradients][:weights_output_gradient], bias_output: gradient[:feed_forward_gradients][:bias_output_gradient] },
            norm1: { gamma: gradient[:norm1_gradients][:gamma_gradient], beta: gradient[:norm1_gradients][:beta_gradient] },
            norm2: { gamma: gradient[:norm2_gradients][:gamma_gradient], beta: gradient[:norm2_gradients][:beta_gradient] }
          }
        end
      }
    end

    # Returns references to trainable arrays; SGD updates these arrays in place.
    def parameters
      unless @embedding.respond_to?(:weights) && @blocks.all? { |block| block.respond_to?(:attention) && block.respond_to?(:feed_forward) && block.respond_to?(:norm1) && block.respond_to?(:norm2) }
        raise ArgumentError, "full trainable parameters require an embedding with weights and trainable Transformer blocks"
      end
      {
        embedding: @embedding.weights,
        output_projection: { weights: @output_projection.weights, bias: @output_projection.bias },
        final_norm: { gamma: @final_norm.gamma, beta: @final_norm.beta },
        blocks: @blocks.map do |block|
          {
            attention: block.attention.weights,
            feed_forward: {
              weights_input: block.feed_forward.weights_input, bias_hidden: block.feed_forward.bias_hidden,
              weights_output: block.feed_forward.weights_output, bias_output: block.feed_forward.bias_output
            },
            norm1: { gamma: block.norm1.gamma, beta: block.norm1.beta },
            norm2: { gamma: block.norm2.gamma, beta: block.norm2.beta }
          }
        end
      }
    end

    # Restore trainable parameters from a compatible parameter tree in place.
    def load_parameters!(source)
      target = parameters
      validate_parameter_tree!(target, source)
      copy_parameter_tree!(target, source)
      self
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

    def validate_parameter_tree!(target, source, path = "parameters")
      case target
      when Array
        raise ArgumentError, "parameter shape mismatch at #{path}" unless source.is_a?(Array) && target.length == source.length
        target.each_index { |i| validate_parameter_tree!(target[i], source[i], "#{path}[#{i}]") }
      when Hash
        unless source.is_a?(Hash) && target.keys.sort_by(&:to_s) == source.keys.sort_by(&:to_s)
          raise ArgumentError, "parameter keys mismatch at #{path}"
        end
        target.each { |key, value| validate_parameter_tree!(value, source[key], "#{path}[#{key}]") }
      else
        unless source.is_a?(Numeric) && source.finite?
          raise ArgumentError, "invalid parameter value at #{path}"
        end
      end
    end

    def copy_parameter_tree!(target, source)
      case target
      when Array
        target.each_index { |i| copy_parameter_tree!(target[i], source[i]) }
      when Hash
        target.each_key { |key| copy_parameter_tree!(target[key], source[key]) }
      else
        # Numeric leaves are replaced by their parent containers when arrays/hashes are copied.
      end
      if target.is_a?(Array) && target.all? { |v| v.is_a?(Numeric) }
        target.replace(source.map(&:to_f))
      elsif target.is_a?(Hash)
        target.each_key do |key|
          if target[key].is_a?(Numeric)
            target[key] = source[key].to_f
          end
        end
      end
    end

    def validate_token_ids!(ids)
      unless ids.is_a?(Array) && !ids.empty? && ids.all? { |id| id.is_a?(Integer) && id >= 0 && id < @vocab_size }
        raise ArgumentError, "token_ids must be a non-empty array of IDs within vocabulary range"
      end
    end
    def validate_vector!(vector, name)
      unless vector.is_a?(Array) && vector.length == @embedding_dim && vector.all? { |x| x.is_a?(Numeric) && x.finite? }
        raise ArgumentError, "#{name} must return a finite vector of dimension #{@embedding_dim}"
      end
    end
    def validate_sequence!(sequence, length, name)
      unless sequence.is_a?(Array) && sequence.length == length && sequence.all? { |row| row.is_a?(Array) && row.length == @embedding_dim && row.all? { |x| x.is_a?(Numeric) && x.finite? } }
        raise ArgumentError, "#{name} must return shape [#{length}, #{@embedding_dim}]"
      end
    end
  end
end
