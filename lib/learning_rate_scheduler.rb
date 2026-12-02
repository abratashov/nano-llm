# frozen_string_literal: true

module NanoLLM
  class LearningRateScheduler
    def initialize(initial_rate:, epochs:, type: 'constant', decay_rate: 0.95, minimum_rate: 0.0)
      validate_type!(type)
      validate_positive_rate!(initial_rate)
      validate_epochs!(epochs)
      validate_decay_rate!(decay_rate)
      validate_minimum_rate!(minimum_rate)

      @type = type
      @initial_rate = initial_rate.to_f
      @epochs = epochs
      @decay_rate = decay_rate.to_f
      @minimum_rate = minimum_rate.to_f
    end

    def rate_for(epoch)
      raise ArgumentError, 'epoch must be a positive integer' unless epoch.is_a?(Integer) && epoch.positive?

      rate = case @type
             when 'constant' then @initial_rate
             when 'exponential' then exponential_rate(epoch)
             when 'cosine' then cosine_rate(epoch)
             end
      [rate, @minimum_rate].max
    end

    private

    def validate_type!(type)
      valid = %w[constant exponential cosine].include?(type)
      raise ArgumentError, 'scheduler type must be constant, exponential, or cosine' unless valid
    end

    def validate_positive_rate!(rate)
      valid = rate.is_a?(Numeric) && rate.positive? && rate.finite?
      raise ArgumentError, 'initial_rate must be positive and finite' unless valid
    end

    def validate_epochs!(epochs)
      valid = epochs.is_a?(Integer) && epochs.positive?
      raise ArgumentError, 'epochs must be a positive integer' unless valid
    end

    def validate_decay_rate!(rate)
      valid = rate.is_a?(Numeric) && rate.positive? && rate <= 1 && rate.finite?
      raise ArgumentError, 'decay_rate must be in (0, 1]' unless valid
    end

    def validate_minimum_rate!(rate)
      valid = rate.is_a?(Numeric) && rate >= 0 && rate.finite?
      raise ArgumentError, 'minimum_rate must be non-negative and finite' unless valid
    end

    def exponential_rate(epoch)
      @initial_rate * (@decay_rate**(epoch - 1))
    end

    def cosine_rate(epoch)
      progress = @epochs == 1 ? 1.0 : (epoch - 1).to_f / (@epochs - 1)
      @minimum_rate + ((@initial_rate - @minimum_rate) * (1.0 + Math.cos(Math::PI * progress)) / 2.0)
    end
  end
end
