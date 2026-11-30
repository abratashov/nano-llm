require_relative "text_generator"

module NanoLLM
  class ChatSession
    attr_reader :history

    def initialize(tokenizer:, generator:, max_history_turns: 10, max_new_tokens: 24, context_length: nil, system_prompt: nil,
                   retriever: nil, fallback_response: nil)
      raise ArgumentError, "tokenizer must respond to encode, decode, and token_to_id" unless tokenizer.respond_to?(:encode) && tokenizer.respond_to?(:decode) && tokenizer.respond_to?(:token_to_id)
      raise ArgumentError, "generator must respond to generate" unless generator.respond_to?(:generate)
      raise ArgumentError, "max_history_turns must be a positive integer" unless max_history_turns.is_a?(Integer) && max_history_turns.positive?
      raise ArgumentError, "max_new_tokens must be a positive integer" unless max_new_tokens.is_a?(Integer) && max_new_tokens.positive?
      raise ArgumentError, "context_length must be a positive integer" if context_length && (!context_length.is_a?(Integer) || !context_length.positive?)
      raise ArgumentError, "system_prompt must be a string or nil" unless system_prompt.nil? || system_prompt.is_a?(String)
      raise ArgumentError, "retriever must respond to retrieve" if retriever && !retriever.respond_to?(:retrieve)
      unless fallback_response.nil? || (fallback_response.is_a?(String) && !fallback_response.strip.empty?)
        raise ArgumentError, "fallback_response must be a non-empty string or nil"
      end
      @tokenizer, @generator = tokenizer, generator
      @max_history_turns, @max_new_tokens = max_history_turns, max_new_tokens
      @context_length, @system_prompt = context_length, system_prompt&.strip
      @retriever, @fallback_response = retriever, fallback_response&.strip
      @eos_id = tokenizer.token_to_id["<EOS>"]
      @history = []
    end

    def reply(user_message)
      raise ArgumentError, "message must be a non-empty string" unless user_message.is_a?(String) && !user_message.strip.empty?
      @history << { role: "user", content: user_message.strip }
      retrieval = @retriever&.retrieve(user_message)
      response = if retrieval
        retrieval.answer
      elsif @retriever && @fallback_response
        @fallback_response
      else
        generate_response
      end
      @history << { role: "assistant", content: response }
      response
    end

    def reset
      @history.clear
    end

    private

    def generate_response
      prompt = build_prompt(recent_turns)
      generated = @generator.generate(prompt: prompt, max_new_tokens: @max_new_tokens,
                                  strategy: :greedy, eos_token_id: @eos_id)
      new_ids = generated.drop(prompt.length)
      stop_ids = %w[<EOS> <SEP> <USER> <ASSISTANT> <BOS>].filter_map { |token| @tokenizer.token_to_id[token] }
      new_ids = new_ids.take_while { |id| !stop_ids.include?(id) }
      @tokenizer.decode(new_ids, skip_special_tokens: true).strip
    end

    def recent_turns
      user_indices = @history.each_index.select { |index| @history[index][:role] == "user" }
      start_index = user_indices.last(@max_history_turns).first || 0
      @history.drop(start_index)
    end

    def build_prompt(messages)
      selected = messages.dup
      prompt = encode_history(selected)
      budget = @context_length ? [@context_length - @max_new_tokens, 1].max : nil
      while budget && prompt.length > budget && selected.length > 2
        selected.shift(2) # remove the oldest user/assistant pair
        prompt = encode_history(selected)
      end
      if budget && prompt.length > budget
        # Keep the most recent user message, trimming its content from the left.
        latest = selected.last
        if latest && latest[:role] == "user"
          header = encode_history(selected[0...-1])
          content_ids = @tokenizer.encode(latest[:content])
          available = [budget - header.length - @tokenizer.encode("<USER> <SEP> <ASSISTANT>").length, 0].max
          selected[-1] = latest.merge(content: @tokenizer.decode(content_ids.last(available)))
          prompt = encode_history(selected)
        end
      end
      prompt
    end


    def encode_history(messages)
      tokens = ["<BOS>"]
      if @system_prompt && !@system_prompt.empty?
        tokens.concat(["<USER>", "System: #{@system_prompt}", "<SEP>"])
      end
      messages.each do |message|
        role_token = message[:role] == "user" ? "<USER>" : "<ASSISTANT>"
        tokens.concat([role_token, message[:content], "<SEP>"])
      end
      # Match the training prompt format: generation begins after the assistant role.
      tokens << "<ASSISTANT>"
      @tokenizer.encode(tokens.join(" "))
    end
  end
end
