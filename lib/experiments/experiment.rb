# frozen_string_literal: true

require 'yaml'
require_relative '../data/tokenizer'
require_relative '../data/dataset'
require_relative '../data/conversation_encoder'
require_relative '../nn/embedding'
require_relative '../nn/positional_encoding'
require_relative '../nn/multi_head_attention'
require_relative '../nn/feed_forward'
require_relative '../nn/transformer_block'
require_relative '../nn/decoder_only_transformer'
require_relative '../training/language_model_loss'
require_relative '../training/sgd'
require_relative '../training/optimizers'
require_relative '../training/learning_rate_scheduler'
require_relative '../training/trainer'
require_relative '../evaluation/evaluation'
require_relative '../runtime/text_generator'
require_relative '../nn/model_factory'
require_relative 'experiment_runner'

module NanoLLM
  class Experiment
    include ExperimentConfiguration

    attr_reader :tokenizer, :model, :training_history, :results

    DEFAULT_CONFIG_PATH = File.expand_path('../../artefacts/nano-llm-plato/config.yml', __dir__).freeze
    HELD_OUT_GENERATION_PROMPTS = [
      { category: 'greeting', conversation: [{ role: 'user', content: 'Hello!' }] },
      { category: 'plato', conversation: [{ role: 'user', content: 'What did Plato mean by the cave?' }] },
      { category: 'multi_turn', conversation: [
        { role: 'user', content: 'What is a function?' },
        { role: 'assistant', content: 'A function performs a task.' },
        { role: 'user', content: 'How is it reused?' }
      ] },
      { category: 'uncertain', conversation: [{ role: 'user', content: 'I am unsure what you mean.' }] },
      { category: 'out_of_scope', conversation: [{ role: 'user', content: "Can you predict tomorrow's stock price?" }] }
    ].freeze

    def initialize(config: nil, **overrides)
      @config = load_config(config)
      apply_legacy_overrides!(overrides)
      validate_config!
    end

    def run(train_path:, validation_path:, test_path: nil)
      state = ExperimentRunner.new(@config).run(
        train_path: train_path,
        validation_path: validation_path,
        test_path: test_path
      )
      @tokenizer = state[:tokenizer]
      @model = state[:model]
      @training_history = state[:training_history]
      @results = state[:results]
    end

    private

    def load_config(config)
      source = config || YAML.load_file(DEFAULT_CONFIG_PATH, permitted_classes: [], aliases: false)
      ModelFactory.symbolize_keys(source)
    end

    def apply_legacy_overrides!(overrides)
      allowed = %i[epochs learning_rate seed batch_size]
      unknown = overrides.keys - allowed
      raise ArgumentError, "unknown experiment options: #{unknown.join(', ')}" unless unknown.empty?

      overrides.each { |key, value| @config[:training][key] = value }
    end
  end
end
