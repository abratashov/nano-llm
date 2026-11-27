require_relative "text_generator"

module NanoLLM
  class ChatSession
    attr_reader :history

    def initialize(tokenizer:, generator:, max_history_turns: 10, max_new_tokens: 24)
      raise ArgumentError, "tokenizer must respond to encode, decode, and token_to_id" unless tokenizer.respond_to?(:encode) && tokenizer.respond_to?(:decode) && tokenizer.respond_to?(:token_to_id)
      raise ArgumentError, "generator must respond to generate" unless generator.respond_to?(:generate)
      raise ArgumentError, "max_history_turns must be a positive integer" unless max_history_turns.is_a?(Integer) && max_history_turns.positive?
      raise ArgumentError, "max_new_tokens must be a positive integer" unless max_new_tokens.is_a?(Integer) && max_new_tokens.positive?
      @tokenizer, @generator = tokenizer, generator
      @max_history_turns, @max_new_tokens = max_history_turns, max_new_tokens
      @eos_id = tokenizer.token_to_id["<EOS>"]
      @history = []
    end

    def reply(user_message)
      raise ArgumentError, "message must be a non-empty string" unless user_message.is_a?(String) && !user_message.strip.empty?
      @history << { role: "user", content: user_message.strip }
      prompt = encode_history(recent_turns) + @tokenizer.encode("<ASSISTANT>")
      generated = @generator.generate(prompt: prompt, max_new_tokens: @max_new_tokens,
                                  strategy: :greedy, eos_token_id: @eos_id)
      new_ids = generated.drop(prompt.length)
      stop_ids = %w[<EOS> <SEP> <USER> <ASSISTANT> <BOS>].filter_map { |token| @tokenizer.token_to_id[token] }
      new_ids = new_ids.take_while { |id| !stop_ids.include?(id) }
      response = @tokenizer.decode(new_ids, skip_special_tokens: true).strip
      @history << { role: "assistant", content: response }
      response
    end

    def reset
      @history.clear
    end

    private

    def recent_turns
      user_indices = @history.each_index.select { |index| @history[index][:role] == "user" }
      start_index = user_indices.last(@max_history_turns).first || 0
      @history.drop(start_index)
    end

    def encode_history(messages)
      tokens = ["<BOS>"]
      messages.each do |message|
        role_token = message[:role] == "user" ? "<USER>" : "<ASSISTANT>"
        tokens.concat([role_token, message[:content], "<SEP>"])
      end
      @tokenizer.encode(tokens.join(" "))
    end
  end
end
