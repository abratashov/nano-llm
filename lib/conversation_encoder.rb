module NanoLLM
  class ConversationEncoder
    def initialize(tokenizer:)
      raise ArgumentError, "tokenizer must respond to encode" unless tokenizer.respond_to?(:encode)
      @tokenizer = tokenizer
    end

    def encode(conversation)
      raise ArgumentError, "conversation must be a non-empty array" unless conversation.is_a?(Array) && !conversation.empty?
      parts = ["<BOS>"]
      conversation.each do |message|
        raise ArgumentError, "message must contain role and content" unless message.is_a?(Hash)
        role = message[:role] || message["role"]
        content = message[:content] || message["content"]
        role_token = { "user" => "<USER>", "assistant" => "<ASSISTANT>" }[role]
        raise ArgumentError, "unsupported message role: #{role.inspect}" unless role_token
        raise ArgumentError, "message content must be a non-empty string" unless content.is_a?(String) && !content.strip.empty?
        parts << role_token << content << "<SEP>"
      end
      parts << "<EOS>"
      @tokenizer.encode(parts.join(" "))
    end

    def encode_dataset(dataset)
      raise ArgumentError, "dataset must respond to conversations" unless dataset.respond_to?(:conversations)
      dataset.conversations.map { |conversation| encode(conversation) }
    end
  end
end
