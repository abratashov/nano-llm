# frozen_string_literal: true

module NanoLLM
  module TextGeneratorValidation
    private

    def validate_prompt!(prompt)
      valid = prompt.is_a?(Array) && !prompt.empty? && prompt.all? do |id|
        id.is_a?(Integer) && id >= 0 && id < @model.vocab_size
      end
      raise ArgumentError, 'prompt must be a non-empty array of token IDs within the model vocabulary' unless valid
    end

    def validate_max_new_tokens!(value)
      return if value.is_a?(Integer) && value >= 0

      raise ArgumentError, 'max_new_tokens must be a non-negative integer'
    end

    def validate_generation_options!(settings)
      validate_strategy!(settings[:strategy])
      validate_stop_condition!(settings[:stop_condition])
      validate_disallowed_ids!(settings[:disallowed_token_ids])
      validate_temperature!(settings[:temperature])
      validate_top_k!(settings[:top_k])
      validate_top_p!(settings[:top_p])
      validate_repetition_penalty!(settings[:repetition_penalty])
      validate_eos_token!(settings[:eos_token_id])
    end

    def validate_strategy!(strategy)
      return if %i[greedy sample].include?(strategy)

      raise ArgumentError, 'strategy must be :greedy or :sample'
    end

    def validate_stop_condition!(condition)
      return if condition.nil? || condition.respond_to?(:call)

      raise ArgumentError, 'stop_condition must respond to call'
    end

    def validate_disallowed_ids!(ids)
      valid = ids.is_a?(Array) && ids.all? do |id|
        id.is_a?(Integer) && id >= 0 && id < @model.vocab_size
      end
      return if valid && ids.uniq.length < @model.vocab_size

      raise ArgumentError, 'disallowed_token_ids must contain valid token IDs and leave at least one token available'
    end

    def validate_temperature!(temperature)
      return if temperature.is_a?(Numeric) && temperature.finite? && temperature.positive?

      raise ArgumentError, 'temperature must be a positive finite number'
    end

    def validate_top_k!(top_k)
      return unless top_k
      return if top_k.is_a?(Integer) && top_k.positive? && top_k <= @model.vocab_size

      raise ArgumentError, 'top_k must be an integer between 1 and vocab_size'
    end

    def validate_top_p!(top_p)
      return if top_p.is_a?(Numeric) && top_p.finite? && top_p.positive? && top_p <= 1.0

      raise ArgumentError, 'top_p must be in (0, 1]'
    end

    def validate_repetition_penalty!(penalty)
      return if penalty.is_a?(Numeric) && penalty.finite? && penalty >= 1.0

      raise ArgumentError, 'repetition_penalty must be a finite number >= 1'
    end

    def validate_eos_token!(token_id)
      invalid = !token_id.nil? &&
                (!token_id.is_a?(Integer) || token_id.negative? || token_id >= @model.vocab_size)
      return unless invalid

      raise ArgumentError, 'eos_token_id must be within the model vocabulary'
    end

    def validate_logits!(row)
      valid = row.is_a?(Array) && row.length == @model.vocab_size &&
              row.all? { |value| value.is_a?(Numeric) && value.finite? }
      raise ArgumentError, 'model must return finite logits matching vocab_size' unless valid
    end
  end

  module TextGeneratorSampling
    private

    def sample(logits, settings)
      candidates = sorted_candidates(logits, settings[:top_k])
      weights = candidate_weights(candidates, settings[:temperature])
      candidates, weights = filter_top_p(candidates, weights, settings[:top_p])
      weighted_choice(candidates, weights)
    end

    def sorted_candidates(logits, top_k)
      candidates = logits.each_with_index.to_a.sort_by { |value, _| -value }
      top_k ? candidates.first(top_k) : candidates
    end

    def candidate_weights(candidates, temperature)
      max_logit = candidates.map(&:first).max
      candidates.map { |value, _| Math.exp((value - max_logit) / temperature) }
    end

    def filter_top_p(candidates, weights, top_p)
      return [candidates, weights] unless top_p < 1.0

      keep_count = top_p_keep_count(weights, top_p)
      count = (keep_count || (candidates.length - 1)) + 1
      [candidates.first(count), weights.first(count)]
    end

    def top_p_keep_count(weights, top_p)
      total = weights.sum
      cumulative = 0.0
      weights.each_index.find do |index|
        cumulative += weights[index] / total
        cumulative >= top_p
      end
    end

    def weighted_choice(candidates, weights)
      threshold = @random.rand * weights.sum
      cumulative = 0.0
      candidates.each_with_index do |(_value, token_id), index|
        cumulative += weights[index]
        return token_id if threshold < cumulative
      end
      candidates.last[1]
    end
  end

  class TextGenerator
    DEFAULT_OPTIONS = {
      strategy: :greedy,
      temperature: 1.0,
      top_k: nil,
      top_p: 1.0,
      repetition_penalty: 1.0,
      eos_token_id: nil,
      stop_condition: nil,
      disallowed_token_ids: []
    }.freeze
    OPTION_KEYS = DEFAULT_OPTIONS.keys.freeze

    include TextGeneratorValidation
    include TextGeneratorSampling

    def initialize(model:, seed: 42, context_length: nil)
      validate_model!(model)
      validate_context_length!(context_length)
      @model = model
      @random = Random.new(seed)
      @context_length = context_length
    end

    def generate(prompt:, max_new_tokens:, **options)
      settings = generation_settings(options)
      validate_prompt!(prompt)
      validate_max_new_tokens!(max_new_tokens)
      validate_generation_options!(settings)
      generate_tokens(prompt, max_new_tokens, settings)
    end

    private

    def validate_model!(model)
      return if model.respond_to?(:forward) && model.respond_to?(:vocab_size)

      raise ArgumentError, 'model must respond to forward and vocab_size'
    end

    def validate_context_length!(context_length)
      return unless context_length
      return if context_length.is_a?(Integer) && context_length.positive?

      raise ArgumentError, 'context_length must be a positive integer'
    end

    def generation_settings(options)
      unknown = options.keys - OPTION_KEYS
      raise ArgumentError, "unknown generation options: #{unknown.join(', ')}" unless unknown.empty?

      DEFAULT_OPTIONS.merge(options)
    end

    def generate_tokens(prompt, max_new_tokens, settings)
      generated = prompt.dup
      max_new_tokens.times do
        next_id = generate_next_token(generated, settings)
        generated << next_id
        break if generation_stopped?(generated, prompt.length, next_id, settings)
      end
      generated
    end

    def generate_next_token(generated, settings)
      logits = model_logits(generated)
      adjusted = adjusted_logits(logits, generated, settings)
      select_token(adjusted, settings)
    end

    def model_logits(generated)
      context = @context_length ? generated.last(@context_length) : generated
      logits = @model.forward(context)
      row = logits.is_a?(Array) && logits.last
      validate_logits!(row)
      row
    end

    def adjusted_logits(logits, generated, settings)
      adjusted = apply_repetition_penalty(logits, generated, settings[:repetition_penalty]).dup
      settings[:disallowed_token_ids].each { |id| adjusted[id] = -Float::INFINITY }
      adjusted
    end

    def select_token(logits, settings)
      return logits.each_with_index.max_by { |value, _| value }[1] if settings[:strategy] == :greedy

      sample(logits, settings)
    end

    def generation_stopped?(generated, prompt_length, next_id, settings)
      generated_ids = generated.drop(prompt_length)
      callback_stop = settings[:stop_condition]&.call(generated_ids)
      callback_stop || (!settings[:eos_token_id].nil? && next_id == settings[:eos_token_id])
    end

    def apply_repetition_penalty(logits, generated, penalty)
      return logits if penalty.to_f.between?(0.999999, 1.000001)

      adjusted = logits.dup
      generated.uniq.each do |token_id|
        adjusted[token_id] = adjusted[token_id] >= 0 ? adjusted[token_id] / penalty : adjusted[token_id] * penalty
      end
      adjusted
    end
  end
end
