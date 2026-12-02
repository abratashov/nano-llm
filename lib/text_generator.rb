module NanoLLM
  class TextGenerator
    def initialize(model:, seed: 42, context_length: nil)
      raise ArgumentError, "model must respond to forward and vocab_size" unless model.respond_to?(:forward) && model.respond_to?(:vocab_size)
      if context_length && (!context_length.is_a?(Integer) || !context_length.positive?)
        raise ArgumentError, "context_length must be a positive integer"
      end
      @model, @random, @context_length = model, Random.new(seed), context_length
    end

    # Returns prompt plus generated token IDs. Sampling supports temperature, top-k,
    # nucleus (top-p), and repetition penalty.
    def generate(prompt:, max_new_tokens:, strategy: :greedy, temperature: 1.0,
                top_k: nil, top_p: 1.0, repetition_penalty: 1.0, eos_token_id: nil,
                stop_condition: nil, disallowed_token_ids: [])
      validate_prompt!(prompt)
      raise ArgumentError, "max_new_tokens must be a non-negative integer" unless max_new_tokens.is_a?(Integer) && max_new_tokens >= 0
      raise ArgumentError, "strategy must be :greedy or :sample" unless %i[greedy sample].include?(strategy)
      unless stop_condition.nil? || stop_condition.respond_to?(:call)
        raise ArgumentError, "stop_condition must respond to call"
      end
      unless disallowed_token_ids.is_a?(Array) &&
          disallowed_token_ids.all? { |id| id.is_a?(Integer) && id >= 0 && id < @model.vocab_size } &&
          disallowed_token_ids.uniq.length < @model.vocab_size
        raise ArgumentError, "disallowed_token_ids must contain valid token IDs and leave at least one token available"
      end
      unless temperature.is_a?(Numeric) && temperature.finite? && temperature.positive?
        raise ArgumentError, "temperature must be a positive finite number"
      end
      if top_k && (!top_k.is_a?(Integer) || !top_k.positive? || top_k > @model.vocab_size)
        raise ArgumentError, "top_k must be an integer between 1 and vocab_size"
      end
      unless top_p.is_a?(Numeric) && top_p.finite? && top_p.positive? && top_p <= 1.0
        raise ArgumentError, "top_p must be in (0, 1]"
      end
      unless repetition_penalty.is_a?(Numeric) && repetition_penalty.finite? && repetition_penalty >= 1.0
        raise ArgumentError, "repetition_penalty must be a finite number >= 1"
      end
      if !eos_token_id.nil? && (!eos_token_id.is_a?(Integer) || eos_token_id < 0 || eos_token_id >= @model.vocab_size)
        raise ArgumentError, "eos_token_id must be within the model vocabulary"
      end

      generated = prompt.dup
      max_new_tokens.times do
        context = @context_length ? generated.last(@context_length) : generated
        logits = @model.forward(context)
        row = logits.is_a?(Array) && logits.last
        validate_logits!(row)
        adjusted = apply_repetition_penalty(row, generated, repetition_penalty).dup
        disallowed_token_ids.each { |id| adjusted[id] = -Float::INFINITY }
        next_id = strategy == :greedy ? adjusted.each_with_index.max_by { |value, _| value }[1] : sample(adjusted, temperature, top_k, top_p)
        generated << next_id
        break if stop_condition&.call(generated.drop(prompt.length))
        break if !eos_token_id.nil? && next_id == eos_token_id
      end
      generated
    end

    private

    def validate_prompt!(prompt)
      unless prompt.is_a?(Array) && !prompt.empty? && prompt.all? { |id| id.is_a?(Integer) && id >= 0 && id < @model.vocab_size }
        raise ArgumentError, "prompt must be a non-empty array of token IDs within the model vocabulary"
      end
    end

    def validate_logits!(row)
      unless row.is_a?(Array) && row.length == @model.vocab_size && row.all? { |value| value.is_a?(Numeric) && value.finite? }
        raise ArgumentError, "model must return finite logits matching vocab_size"
      end
    end

    def apply_repetition_penalty(logits, generated, penalty)
      return logits if penalty == 1.0
      adjusted = logits.dup
      generated.uniq.each do |token_id|
        adjusted[token_id] = adjusted[token_id] >= 0 ? adjusted[token_id] / penalty : adjusted[token_id] * penalty
      end
      adjusted
    end

    def sample(logits, temperature, top_k, top_p)
      candidates = logits.each_with_index.to_a.sort_by { |value, _| -value }
      candidates = candidates.first(top_k) if top_k
      max_logit = candidates.map(&:first).max
      weights = candidates.map { |value, _| Math.exp((value - max_logit) / temperature) }
      if top_p < 1.0
        total = weights.sum
        cumulative = 0.0
        keep_count = weights.each_index.find do |index|
          cumulative += weights[index] / total
          cumulative >= top_p
        end
        candidates = candidates.first((keep_count || candidates.length - 1) + 1)
        weights = weights.first(candidates.length)
      end
      total = weights.sum
      threshold = @random.rand * total
      cumulative = 0.0
      candidates.each_with_index do |(_value, token_id), index|
        cumulative += weights[index]
        return token_id if threshold < cumulative
      end
      candidates.last[1]
    end
  end
end
