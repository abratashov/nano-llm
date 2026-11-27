module NanoLLM
  class LanguageModelLoss
    def initialize(ignore_index: nil)
      @ignore_index = ignore_index
    end

    # Computes next-token cross-entropy from logits and a token sequence.
    # logits[t] predicts tokens[t + 1]; the final logits row is unused.
    def forward(logits, tokens, target_mask: nil)
      validate_inputs(logits, tokens, target_mask)
      losses = []

      (0...tokens.length - 1).each do |position|
        target = tokens[position + 1]
        next if @ignore_index == target
        next if target_mask && !target_mask[position + 1]

        probabilities = softmax(logits[position])
        probability = probabilities[target]
        losses << -Math.log([probability, Float::MIN].max)
      end

      raise ArgumentError, "No targets available to calculate loss" if losses.empty?

      losses.sum / losses.length.to_f
    end

    # Returns the sum of valid next-token losses and the number of targets.
    # This supports corpus-level token-weighted evaluation without changing #forward.
    def loss_sum_and_count(logits, tokens, target_mask: nil)
      validate_inputs(logits, tokens, target_mask)
      losses = []

      (0...tokens.length - 1).each do |position|
        target = tokens[position + 1]
        next if @ignore_index == target
        next if target_mask && !target_mask[position + 1]

        probability = softmax(logits[position])[target]
        losses << -Math.log([probability, Float::MIN].max)
      end

      raise ArgumentError, "No targets available to calculate loss" if losses.empty?
      { loss_sum: losses.sum, target_count: losses.length }
    end

    # Gradient of averaged next-token cross-entropy with respect to logits.
    # Each valid row is (softmax(logits) - one_hot(target)) / valid_positions.
    # Ignored target rows and the final unused logits row contain zeros.
    def backward(logits, tokens, target_mask: nil)
      validate_inputs(logits, tokens, target_mask)
      positions = (0...tokens.length - 1).reject do |position|
        @ignore_index == tokens[position + 1] || (target_mask && !target_mask[position + 1])
      end
      raise ArgumentError, "No targets available to calculate gradient" if positions.empty?


      gradient = Array.new(logits.length) { Array.new(logits.first.length, 0.0) }
      scale = 1.0 / positions.length


      positions.each do |position|
        row = softmax(logits[position])
        row[tokens[position + 1]] -= 1.0
        row.map! { |value| value * scale }
        gradient[position] = row
      end

      gradient
    end

    private

    def validate_inputs(logits, tokens, target_mask = nil)
      unless logits.is_a?(Array) && tokens.is_a?(Array) && tokens.length >= 2
        raise ArgumentError, "Expected logits and a token sequence with at least two tokens"
      end

      unless logits.length >= tokens.length - 1
        raise ArgumentError, "Not enough logits rows for next-token targets"
      end

      vocab_size = logits.first&.length
      unless vocab_size.is_a?(Integer) && vocab_size.positive?
        raise ArgumentError, "Logits must have a non-empty vocabulary dimension"
      end

      logits.first(tokens.length - 1).each do |row|
        unless row.is_a?(Array) && row.length == vocab_size && row.all? { |value| value.is_a?(Numeric) && value.finite? }
          raise ArgumentError, "Logits must be finite numeric rows of consistent vocabulary size"
        end
      end

      if target_mask && !(target_mask.is_a?(Array) && target_mask.length == tokens.length && target_mask.all? { |value| value == true || value == false })
        raise ArgumentError, "target_mask must be a boolean array matching tokens length"
      end

      tokens.each do |token|
        unless token.is_a?(Integer) && token >= 0 && token < vocab_size
          raise ArgumentError, "Token IDs must be integers within the vocabulary range"
        end
      end
    end


    def softmax(logits)
      max_logit = logits.max
      exponents = logits.map { |value| Math.exp(value - max_logit) }
      sum = exponents.sum
      exponents.map { |value| value / sum }
    end
  end
end
