# Model configuration loading and validation for nano-llm.
module NanoLLM
  class Configuration
    REQUIRED_ARCHITECTURE_KEYS = %i[
      vocab_size embedding_dim num_layers num_heads feed_forward_dim context_length
    ].freeze
    REQUIRED_TRAINING_KEYS = %i[batch_size epochs learning_rate seed].freeze

    attr_reader :model_name, :architecture, :training

    def initialize(model_name:, architecture:, training:)
      @model_name = model_name
      @architecture = architecture.dup.freeze
      @training = training.dup.freeze
      validate!
      freeze
    end

    def self.load(path)
      Kernel.load(path)
      config = Object.const_get(:NANO_LLM_MODEL_CONFIG)
      new(**config)
    ensure
      Object.send(:remove_const, :NANO_LLM_MODEL_CONFIG) if Object.const_defined?(:NANO_LLM_MODEL_CONFIG, false)
    end

    def [](section)
      case section
      when :architecture then architecture
      when :training then training
      else raise KeyError, "unknown configuration section: #{section.inspect}"
      end
    end

    private

    def validate!
      raise ArgumentError, "model_name must be a non-empty string" unless model_name.is_a?(String) && !model_name.empty?
      validate_keys!(:architecture, architecture, REQUIRED_ARCHITECTURE_KEYS)
      validate_keys!(:training, training, REQUIRED_TRAINING_KEYS)

      raise ArgumentError, "architecture type must be a non-empty string" unless architecture[:type].is_a?(String) && !architecture[:type].empty?
      architecture.each do |key, value|
        next if key == :type
        next if key == :vocab_size && value.nil?
        raise ArgumentError, "architecture #{key} must be a positive integer" unless value.is_a?(Integer) && value.positive?
      end
      if architecture[:embedding_dim] % architecture[:num_heads] != 0
        raise ArgumentError, "embedding_dim must be divisible by num_heads"
      end

      training.each do |key, value|
        if key == :learning_rate
          raise ArgumentError, "learning_rate must be a positive number" unless value.is_a?(Numeric) && value.positive?
        elsif key == :seed
          raise ArgumentError, "seed must be an integer" unless value.is_a?(Integer)
        else
          raise ArgumentError, "training #{key} must be a positive integer" unless value.is_a?(Integer) && value.positive?
        end
      end
    end

    def validate_keys!(section, values, required_keys)
      raise ArgumentError, "#{section} must be a hash" unless values.is_a?(Hash)
      missing = required_keys - values.keys
      raise ArgumentError, "missing #{section} keys: #{missing.join(', ')}" unless missing.empty?
    end
  end
end
