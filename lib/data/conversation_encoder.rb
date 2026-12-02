# frozen_string_literal: true

module NanoLLM
  class ConversationEncoder
    def initialize(tokenizer:)
      raise ArgumentError, 'tokenizer must respond to encode' unless tokenizer.respond_to?(:encode)

      @tokenizer = tokenizer
    end

    def encode(conversation)
      unless conversation.is_a?(Array) && !conversation.empty?
        raise ArgumentError,
              'conversation must be a non-empty array'
      end

      tokens = ['<BOS>']
      conversation.each { |message| append_message(tokens, message) }
      tokens << '<EOS>'
      encode_token_sequence(tokens)
    end

    # Encodes a conversation and marks only assistant content (plus its terminating
    # separator) as supervised targets. Mask index i corresponds to token i; loss
    # uses the mask on token i+1 because logits at i predict the next token.
    def encode_with_target_mask(conversation)
      tokens = ['<BOS>']
      target_mask = [false]
      conversation.each { |message| append_masked_message(tokens, target_mask, message) }
      tokens << '<EOS>'
      target_mask << true
      { tokens: encode_token_sequence(tokens), target_mask: target_mask }.freeze
    end

    def encode_dataset_with_target_masks(dataset)
      raise ArgumentError, 'dataset must respond to conversations' unless dataset.respond_to?(:conversations)

      dataset.conversations.map { |conversation| encode_with_target_mask(conversation) }
    end

    def encode_dataset(dataset)
      raise ArgumentError, 'dataset must respond to conversations' unless dataset.respond_to?(:conversations)

      dataset.conversations.map { |conversation| encode(conversation) }
    end

    private

    def append_message(tokens, message)
      raise ArgumentError, 'message must contain role and content' unless message.is_a?(Hash)

      role, content = message_values(message)
      tokens << role_token(role)
      tokens.concat(tokenize_content(content))
      tokens << '<SEP>'
    end

    def append_masked_message(tokens, target_mask, message)
      role, content = message_values(message)
      role = role_token(role)
      content_tokens = tokenize_content(content)
      tokens << role
      target_mask << false
      tokens.concat(content_tokens)
      target_mask.concat(Array.new(content_tokens.length, role == '<ASSISTANT>'))
      tokens << '<SEP>'
      target_mask << (role == '<ASSISTANT>')
    end

    def message_values(message)
      role = message[:role] || message['role']
      content = message[:content] || message['content']
      [role, content]
    end

    def role_token(role)
      token = { 'user' => '<USER>', 'assistant' => '<ASSISTANT>' }[role]
      raise ArgumentError, "unsupported message role: #{role.inspect}" unless token

      token
    end

    def tokenize_content(content)
      unless content.is_a?(String) && !content.strip.empty?
        raise ArgumentError,
              'message content must be a non-empty string'
      end

      @tokenizer.tokenize(content)
    end

    def encode_token_sequence(tokens)
      if @tokenizer.respond_to?(:encode_tokens)
        @tokenizer.encode_tokens(tokens)
      else
        @tokenizer.encode(tokens.join(' '))
      end
    end
  end
end
