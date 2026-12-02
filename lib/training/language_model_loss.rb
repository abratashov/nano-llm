# frozen_string_literal: true

module NanoLLM
  class LanguageModelLoss
    def initialize(ignore_index: nil)
      @ignore_index = ignore_index
    end

    # Computes next-token cross-entropy from logits and a token sequence.
    # logits[t] predicts tokens[t + 1]; the final logits row is unused.
    def forward(logits, tokens, target_mask: nil)
      validate_inputs(logits, tokens, target_mask)
      average_loss(losses_for(logits, tokens, target_mask))
    end

    # Returns the sum of valid next-token losses and the number of targets.
    # This supports corpus-level token-weighted evaluation without changing #forward.
    def loss_sum_and_count(logits, tokens, target_mask: nil)
      validate_inputs(logits, tokens, target_mask)
      losses = losses_for(logits, tokens, target_mask)
      { loss_sum: losses.sum, target_count: losses.length }
    end

    # Gradient of averaged next-token cross-entropy with respect to logits.
    # Each valid row is (softmax(logits) - one_hot(target)) / valid_positions.
    # Ignored target rows and the final unused logits row contain zeros.
    def backward(logits, tokens, target_mask: nil)
      validate_inputs(logits, tokens, target_mask)
      positions = target_positions(tokens, target_mask)
      raise ArgumentError, 'No targets available to calculate gradient' if positions.empty?

      gradient_for(logits, tokens, positions)
    end

    private

    def losses_for(logits, tokens, target_mask)
      positions = target_positions(tokens, target_mask)
      raise ArgumentError, 'No targets available to calculate loss' if positions.empty?

      positions.map do |position|
        target = tokens[position + 1]
        probability = softmax(logits[position])[target]
        -Math.log([probability, Float::MIN].max)
      end
    end

    def target_positions(tokens, target_mask)
      (0...(tokens.length - 1)).reject do |position|
        @ignore_index == tokens[position + 1] || (target_mask && !target_mask[position + 1])
      end
    end

    def average_loss(losses)
      raise ArgumentError, 'No targets available to calculate loss' if losses.empty?

      losses.sum / losses.length.to_f
    end

    def gradient_for(logits, tokens, positions)
      gradient = Array.new(logits.length) { Array.new(logits.first.length, 0.0) }
      scale = 1.0 / positions.length

      positions.each do |position|
        gradient[position] = gradient_row(logits[position], tokens[position + 1], scale)
      end

      gradient
    end

    def gradient_row(logits, target, scale)
      row = softmax(logits)
      row[target] -= 1.0
      row.map { |value| value * scale }
    end

    def validate_inputs(logits, tokens, target_mask = nil)
      validate_sequence_pair!(logits, tokens)
      vocab_size = validate_logits!(logits, tokens.length)
      validate_target_mask!(target_mask, tokens.length)
      validate_tokens!(tokens, vocab_size)
    end

    def validate_sequence_pair!(logits, tokens)
      valid = logits.is_a?(Array) && tokens.is_a?(Array) && tokens.length >= 2
      raise ArgumentError, 'Expected logits and a token sequence with at least two tokens' unless valid

      raise ArgumentError, 'Not enough logits rows for next-token targets' if logits.length < tokens.length - 1
    end

    def validate_logits!(logits, token_count)
      vocab_size = logits.first&.length
      valid_vocab = vocab_size.is_a?(Integer) && vocab_size.positive?
      raise ArgumentError, 'Logits must have a non-empty vocabulary dimension' unless valid_vocab

      logits.first(token_count - 1).each { |row| validate_logit_row!(row, vocab_size) }
      vocab_size
    end

    def validate_logit_row!(row, vocab_size)
      valid = row.is_a?(Array) && row.length == vocab_size && row.all? do |value|
        value.is_a?(Numeric) && value.finite?
      end
      raise ArgumentError, 'Logits must be finite numeric rows of consistent vocabulary size' unless valid
    end

    def validate_target_mask!(target_mask, token_count)
      return unless target_mask

      valid = target_mask.is_a?(Array) && target_mask.length == token_count &&
              target_mask.all? { |value| [true, false].include?(value) }
      raise ArgumentError, 'target_mask must be a boolean array matching tokens length' unless valid
    end

    def validate_tokens!(tokens, vocab_size)
      tokens.each { |token| validate_token!(token, vocab_size) }
    end

    def validate_token!(token, vocab_size)
      valid = token.is_a?(Integer) && token >= 0 && token < vocab_size
      raise ArgumentError, 'Token IDs must be integers within the vocabulary range' unless valid
    end

    def softmax(logits)
      max_logit = logits.max
      exponents = logits.map { |value| Math.exp(value - max_logit) }
      sum = exponents.sum
      exponents.map { |value| value / sum }
    end
  end
end
