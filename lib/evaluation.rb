module NanoLLM
  class Evaluation
    def initialize(model:, loss_function:)
      raise ArgumentError, "model must respond to forward" unless model.respond_to?(:forward)
      raise ArgumentError, "loss_function must respond to forward" unless loss_function.respond_to?(:forward)
      @model, @loss_function = model, loss_function
    end

    def evaluate(token_sequences)
      unless token_sequences.is_a?(Array) && !token_sequences.empty? && token_sequences.all? { |s| s.is_a?(Array) && s.length >= 2 }
        raise ArgumentError, "token_sequences must be a non-empty array of sequences (length >= 2)"
      end
      losses = token_sequences.map do |tokens|
        @loss_function.forward(@model.forward(tokens), tokens)
      end
      mean_loss = losses.sum / losses.length.to_f
      { loss: mean_loss, perplexity: Math.exp([mean_loss, 700.0].min), examples: losses.length }
    end
  end
end
