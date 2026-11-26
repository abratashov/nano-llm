module NanoLLM
  class Trainer
    attr_reader :history

    def initialize(model:, loss_function:, epochs: 1)
      unless epochs.is_a?(Integer) && epochs.positive?
        raise ArgumentError, "epochs must be a positive integer"
      end
      unless model.respond_to?(:forward) && loss_function.respond_to?(:forward)
        raise ArgumentError, "model and loss_function must respond to forward"
      end

      @model = model
      @loss_function = loss_function
      @epochs = epochs
      @history = []
    end

    # Trains over token sequences. This PR orchestrates forward/loss and records
    # metrics; parameter updates await end-to-end model backpropagation.
    def fit(token_sequences, on_epoch: nil, &block)
      on_epoch ||= block
      validate_sequences!(token_sequences)
      @history = []


      @epochs.times do |epoch|
        losses = token_sequences.map do |tokens|
          logits = @model.forward(tokens)
          @loss_function.forward(logits, tokens)
        end
        epoch_loss = losses.sum / losses.length.to_f
        metrics = { epoch: epoch + 1, loss: epoch_loss }
        @history << metrics
        on_epoch.call(metrics) if on_epoch
      end

      @history
    end

    private

    def validate_sequences!(token_sequences)
      unless token_sequences.is_a?(Array) && !token_sequences.empty?
        raise ArgumentError, "token_sequences must be a non-empty array"
      end
      token_sequences.each do |tokens|
        unless tokens.is_a?(Array) && tokens.length >= 2 && tokens.all? { |token| token.is_a?(Integer) }
          raise ArgumentError, "Each sequence must contain at least two integer token IDs"
        end
      end
    end
  end
end
