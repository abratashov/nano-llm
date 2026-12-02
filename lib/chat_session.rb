# frozen_string_literal: true

require_relative 'text_generator'

module NanoLLM
  module ChatSessionGeneration
    private

    def generate_response
      prompt = build_prompt(recent_turns)
      generation_options = {
        prompt: prompt,
        max_new_tokens: generation_token_limit,
        strategy: :greedy,
        eos_token_id: @response_size ? nil : @eos_id
      }
      add_word_limit_options(generation_options) if @response_size
      generated = @generator.generate(**generation_options)
      extract_response(generated, prompt)
    end

    def add_word_limit_options(options)
      options[:disallowed_token_ids] = @special_ids
      options[:stop_condition] = lambda do |new_ids|
        generated_text(new_ids).split.length > @response_size
      end
    end

    def extract_response(generated, prompt)
      new_ids = generated.drop(prompt.length)
      return word_limited_response(new_ids) if @response_size

      new_ids = new_ids.take_while { |id| !@stop_ids.include?(id) }
      @tokenizer.decode(new_ids, skip_special_tokens: true).strip
    end

    def word_limited_response(ids)
      words = generated_text(ids).split
      unless words.length >= @response_size
        raise "generation ended before reaching the requested #{@response_size} words"
      end

      words.first(@response_size).join(' ')
    end

    def generation_token_limit
      return @max_new_tokens unless @response_size

      limit = @response_size * ChatSession::MAX_GENERATION_TOKENS_PER_WORD
      return limit unless @context_length

      limit.clamp(1, [@context_length - 4, 1].max)
    end

    def generated_text(ids)
      content_ids = ids.reject { |id| @stop_ids.include?(id) }
      @tokenizer.decode(content_ids, skip_special_tokens: true).strip
    end

    def recent_turns
      user_indices = @history.each_index.select { |index| @history[index][:role] == 'user' }
      start_index = user_indices.last(@max_history_turns).first || 0
      @history.drop(start_index)
    end

    def build_prompt(messages)
      selected = messages.dup
      prompt = encode_history(selected)
      budget = prompt_budget
      while budget && prompt.length > budget && selected.length > 2
        selected.shift(2)
        prompt = encode_history(selected)
      end
      trim_latest_user_message(selected, prompt, budget)
    end

    def prompt_budget
      @context_length ? [@context_length - generation_token_limit, 1].max : nil
    end

    def trim_latest_user_message(selected, prompt, budget)
      latest = selected.last
      return prompt unless budget && prompt.length > budget && latest && latest[:role] == 'user'

      header = encode_history(selected[0...-1])
      selected[-1] = latest.merge(content: trimmed_user_content(latest, budget, header.length))
      encode_history(selected)
    end

    def trimmed_user_content(message, budget, header_length)
      marker_length = @tokenizer.encode('<USER> <SEP> <ASSISTANT>').length
      available = [budget - header_length - marker_length, 0].max
      @tokenizer.decode(@tokenizer.encode(message[:content]).last(available))
    end

    def encode_history(messages)
      tokens = ['<BOS>']
      tokens.push('<USER>', "System: #{@system_prompt}", '<SEP>') if @system_prompt && !@system_prompt.empty?
      messages.each do |message|
        role_token = message[:role] == 'user' ? '<USER>' : '<ASSISTANT>'
        tokens.push(role_token, message[:content], '<SEP>')
      end
      tokens << '<ASSISTANT>'
      @tokenizer.encode(tokens.join(' '))
    end
  end

  module ChatSessionConfiguration
    private

    def validate_initialization!(tokenizer, generator, settings, options)
      unknown = options.keys - ChatSession::OPTION_KEYS
      raise ArgumentError, "unknown chat options: #{unknown.join(', ')}" unless unknown.empty?

      validate_dependencies!(tokenizer, generator)
      validate_settings!(settings)
    end

    def validate_dependencies!(tokenizer, generator)
      unless tokenizer.respond_to?(:encode) && tokenizer.respond_to?(:decode) && tokenizer.respond_to?(:token_to_id)
        raise ArgumentError, 'tokenizer must respond to encode, decode, and token_to_id'
      end
      raise ArgumentError, 'generator must respond to generate' unless generator.respond_to?(:generate)
    end

    def validate_settings!(settings)
      validate_limits!(settings)
      validate_prompt_settings!(settings)
      validate_retriever!(settings[:retriever])
      valid_reset = [true, false].include?(settings[:reset_each_message])
      raise ArgumentError, 'reset_each_message must be true or false' unless valid_reset
    end

    def validate_limits!(settings)
      validate_positive_setting!(settings[:max_history_turns], 'max_history_turns')
      validate_positive_setting!(settings[:max_new_tokens], 'max_new_tokens')
      validate_optional_positive_setting!(settings[:response_size], 'response_size')
      validate_optional_positive_setting!(settings[:context_length], 'context_length')
    end

    def validate_prompt_settings!(settings)
      validate_text_setting!(settings[:system_prompt], 'system_prompt', allow_empty: true)
      validate_text_setting!(settings[:fallback_response], 'fallback_response')
    end

    def validate_positive_setting!(value, name)
      return if value.is_a?(Integer) && value.positive?

      raise ArgumentError, "#{name} must be a positive integer"
    end

    def validate_optional_positive_setting!(value, name)
      return if value.nil?
      return if value.is_a?(Integer) && value.positive?

      raise ArgumentError, "#{name} must be a positive integer or nil"
    end

    def validate_text_setting!(value, name, allow_empty: false)
      return if value.nil?
      return if value.is_a?(String) && (allow_empty || !value.strip.empty?)

      expected = allow_empty ? 'a string or nil' : 'a non-empty string or nil'
      raise ArgumentError, "#{name} must be #{expected}"
    end

    def validate_retriever!(retriever)
      return unless retriever
      return if retriever.respond_to?(:retrieve)

      raise ArgumentError, 'retriever must respond to retrieve'
    end

    def assign_settings(tokenizer, generator, settings)
      @tokenizer = tokenizer
      @generator = generator
      @response_size = settings[:response_size]
      @reset_each_message = settings[:reset_each_message]
      @max_history_turns = settings[:max_history_turns]
      @max_new_tokens = settings[:max_new_tokens]
      assign_prompt_settings(settings)
      @retriever = settings[:retriever]
      initialize_special_tokens(tokenizer)
    end

    def assign_prompt_settings(settings)
      @context_length = settings[:context_length]
      @system_prompt = settings[:system_prompt]&.strip
      @fallback_response = settings[:fallback_response]&.strip
    end

    def initialize_special_tokens(tokenizer)
      @eos_id = tokenizer.token_to_id['<EOS>']
      @stop_ids = %w[<EOS> <SEP> <USER> <ASSISTANT> <BOS>].filter_map { |token| tokenizer.token_to_id[token] }
      @special_ids = tokenizer.token_to_id.filter_map do |token, id|
        id if token.match?(/\A<[^>]+>\z/)
      end
    end
  end

  class ChatSession
    DEFAULT_MAX_NEW_TOKENS = 24
    MAX_GENERATION_TOKENS_PER_WORD = 8
    DEFAULT_OPTIONS = {
      max_history_turns: 10,
      max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
      context_length: nil,
      system_prompt: nil,
      retriever: nil,
      fallback_response: nil,
      response_size: nil,
      reset_each_message: false
    }.freeze
    OPTION_KEYS = DEFAULT_OPTIONS.keys.freeze

    include ChatSessionGeneration
    include ChatSessionConfiguration

    attr_reader :history

    def initialize(tokenizer:, generator:, **options)
      settings = DEFAULT_OPTIONS.merge(options)
      validate_initialization!(tokenizer, generator, settings, options)
      assign_settings(tokenizer, generator, settings)
      @history = []
    end

    def reply(user_message)
      unless user_message.is_a?(String) && !user_message.strip.empty?
        raise ArgumentError,
              'message must be a non-empty string'
      end

      reset if @reset_each_message
      @history << { role: 'user', content: user_message.strip }
      response = resolve_response(user_message)
      @history << { role: 'assistant', content: response }
      response
    end

    private

    def resolve_response(user_message)
      retrieval = @retriever&.retrieve(user_message)
      return retrieval.answer if retrieval
      return @fallback_response if @retriever && @fallback_response

      generate_response
    end

    public

    def reset
      @history.clear
    end
  end
end
