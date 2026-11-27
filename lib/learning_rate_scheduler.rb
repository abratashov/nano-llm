module NanoLLM
  class LearningRateScheduler
    def initialize(type: "constant", initial_rate:, epochs:, decay_rate: 0.95, minimum_rate: 0.0)
      unless %w[constant exponential cosine].include?(type)
        raise ArgumentError, "scheduler type must be constant, exponential, or cosine"
      end
      raise ArgumentError, "initial_rate must be positive and finite" unless initial_rate.is_a?(Numeric) && initial_rate.positive? && initial_rate.finite?
      raise ArgumentError, "epochs must be a positive integer" unless epochs.is_a?(Integer) && epochs.positive?
      raise ArgumentError, "decay_rate must be in (0, 1]" unless decay_rate.is_a?(Numeric) && decay_rate.positive? && decay_rate <= 1 && decay_rate.finite?
      raise ArgumentError, "minimum_rate must be non-negative and finite" unless minimum_rate.is_a?(Numeric) && minimum_rate >= 0 && minimum_rate.finite?
      @type, @initial_rate, @epochs = type, initial_rate.to_f, epochs
      @decay_rate, @minimum_rate = decay_rate.to_f, minimum_rate.to_f
    end

    def rate_for(epoch)
      raise ArgumentError, "epoch must be a positive integer" unless epoch.is_a?(Integer) && epoch.positive?
      rate = case @type
      when "constant" then @initial_rate
      when "exponential" then @initial_rate * (@decay_rate**(epoch - 1))
      when "cosine"
        progress = @epochs == 1 ? 1.0 : (epoch - 1).to_f / (@epochs - 1)
        @minimum_rate + (@initial_rate - @minimum_rate) * (1.0 + Math.cos(Math::PI * progress)) / 2.0
      end
      [rate, @minimum_rate].max
    end
  end
end
