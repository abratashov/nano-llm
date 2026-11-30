module NanoLLM
  class ConversationEncoder
    def initialize(tokenizer:)
      raise ArgumentError, "tokenizer must respond to encode" unless tokenizer.respond_to?(:encode)
      @tokenizer = tokenizer
    end

    def encode(conversation)
      raise ArgumentError, "conversation must be a non-empty array" unless conversation.is_a?(Array) && !conversation.empty?
      tokens = ["<BOS>"]
      conversation.each do |message|
        raise ArgumentError, "message must contain role and content" unless message.is_a?(Hash)
        role = message[:role] || message["role"]
        content = message[:content] || message["content"]
        role_token = { "user" => "<USER>", "assistant" => "<ASSISTANT>" }[role]
        raise ArgumentError, "unsupported message role: #{role.inspect}" unless role_token
        raise ArgumentError, "message content must be a non-empty string" unless content.is_a?(String) && !content.strip.empty?
        tokens << role_token
        tokens.concat(@tokenizer.tokenize(content))
        tokens << "<SEP>"
      end
      tokens << "<EOS>"
      encode_token_sequence(tokens)
    end


    # Encodes a conversation and marks only assistant content (plus its terminating
    # separator) as supervised targets. Mask index i corresponds to token i; loss
    # uses the mask on token i+1 because logits at i predict the next token.
    def encode_with_target_mask(conversation)
      tokens = ["<BOS>"]
      target_mask = [false]
      conversation.each do |message|
        role = message[:role] || message["role"]
        content = message[:content] || message["content"]
        role_token = { "user" => "<USER>", "assistant" => "<ASSISTANT>" }[role]
        raise ArgumentError, "unsupported message role: #{role.inspect}" unless role_token
        raise ArgumentError, "message content must be a non-empty string" unless content.is_a?(String) && !content.strip.empty?
        content_tokens = @tokenizer.tokenize(content)
        tokens << role_token
        target_mask << false
        tokens.concat(content_tokens)
        target_mask.concat(Array.new(content_tokens.length, role == "assistant"))
        tokens << "<SEP>"
        target_mask << (role == "assistant")
      end
      tokens << "<EOS>"
      target_mask << true
      { tokens: encode_token_sequence(tokens), target_mask: target_mask }.freeze
    end


    def encode_dataset_with_target_masks(dataset)
      raise ArgumentError, "dataset must respond to conversations" unless dataset.respond_to?(:conversations)
      dataset.conversations.map { |conversation| encode_with_target_mask(conversation) }
    end

    def encode_dataset(dataset)
      raise ArgumentError, "dataset must respond to conversations" unless dataset.respond_to?(:conversations)
      dataset.conversations.map { |conversation| encode(conversation) }
    end

    private

    def encode_token_sequence(tokens)
      if @tokenizer.respond_to?(:encode_tokens)
        @tokenizer.encode_tokens(tokens)
      else
        @tokenizer.encode(tokens.join(" "))
      end
    end
  end
end
