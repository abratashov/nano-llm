module NanoLLM
  class LanguageModelLoss
    def initialize(ignore_index: nil)
      @ignore_index = ignore_index
    end

    # Computes next-token cross-entropy from logits and a token sequence.
    # logits[t] predicts tokens[t + 1]; the final logits row is unused.
    def forward(logits, tokens)
      validate_inputs(logits, tokens)


      losses = []

      (0...tokens.length - 1).each do |position|
        target = tokens[position + 1]
        next if @ignore_index == target

        row = logits[position]
        probabilities = softmax(row)
        probability = probabilities[target]
        losses << -Math.log([probability, Float::MIN].max)
      end

      raise ArgumentError, "No targets available to calculate loss" if losses.empty?

      losses.sum / losses.length.to_f
    end

    private

    def validate_inputs(logits, tokens)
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
