module NanoLLM
  class Trainer
    attr_reader :history

    def initialize(model:, loss_function:, optimizer: nil, epochs: 1)
      raise ArgumentError, "epochs must be a positive integer" unless epochs.is_a?(Integer) && epochs.positive?
      raise ArgumentError, "model must respond to forward" unless model.respond_to?(:forward)
      raise ArgumentError, "loss_function must respond to forward" unless loss_function.respond_to?(:forward)
      if optimizer
        raise ArgumentError, "model must respond to backward and parameters for training" unless %i[backward parameters].all? { |m| model.respond_to?(m) }
        raise ArgumentError, "loss_function must respond to backward for training" unless loss_function.respond_to?(:backward)
        raise ArgumentError, "optimizer must respond to step" unless optimizer.respond_to?(:step)
      end
      @model, @loss_function, @optimizer, @epochs = model, loss_function, optimizer, epochs
      @history = []
    end

    # Performs online SGD: one forward/backward/update per token sequence.
    def fit(token_sequences, on_epoch: nil, &block)
      on_epoch ||= block
      validate_sequences!(token_sequences)
      @history = []
      @epochs.times do |epoch|
        losses = token_sequences.map do |tokens|
          logits = @model.forward(tokens)
          loss = @loss_function.forward(logits, tokens)
          if @optimizer
            logit_gradient = @loss_function.backward(logits, tokens)
            gradients = @model.backward(logit_gradient)
            @optimizer.step(@model.parameters, gradients)
          end
          loss
        end
        metrics = { epoch: epoch + 1, loss: losses.sum / losses.length.to_f }
        @history << metrics
        on_epoch.call(metrics) if on_epoch
      end
      @history
    end

    private
    def validate_sequences!(sequences)
      unless sequences.is_a?(Array) && !sequences.empty? && sequences.all? do |tokens|
        tokens.is_a?(Array) && tokens.length >= 2 && tokens.all? { |id| id.is_a?(Integer) }
      end
        raise ArgumentError, "token_sequences must be a non-empty array of integer token sequences (length >= 2)"
      end
    end
  end
end
