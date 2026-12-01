require "yaml"
require_relative "tokenizer"
require_relative "dataset"
require_relative "conversation_encoder"
require_relative "embedding"
require_relative "positional_encoding"
require_relative "multi_head_attention"
require_relative "feed_forward"
require_relative "transformer_block"
require_relative "decoder_only_transformer"
require_relative "language_model_loss"
require_relative "sgd"
require_relative "optimizers"
require_relative "learning_rate_scheduler"
require_relative "trainer"
require_relative "evaluation"
require_relative "text_generator"
require_relative "model_factory"

module NanoLLM
  class Experiment
    attr_reader :tokenizer, :model, :training_history, :results

    DEFAULT_CONFIG_PATH = File.expand_path("../artefacts/nano-llm-m1-text-en/config.yml", __dir__).freeze
    HELD_OUT_GENERATION_PROMPTS = [
      { category: "greeting", conversation: [{ role: "user", content: "Hello!" }] },
      { category: "plato", conversation: [{ role: "user", content: "What did Plato mean by the cave?" }] },
      { category: "multi_turn", conversation: [
        { role: "user", content: "What is a function?" },
        { role: "assistant", content: "A function performs a task." },
        { role: "user", content: "How is it reused?" }
      ] },
      { category: "uncertain", conversation: [{ role: "user", content: "I am unsure what you mean." }] },
      { category: "out_of_scope", conversation: [{ role: "user", content: "Can you predict tomorrow's stock price?" }] }
    ].freeze

    def initialize(config: nil, **overrides)
      @config = config ? ModelFactory.symbolize_keys(config) : YAML.load_file(DEFAULT_CONFIG_PATH, permitted_classes: [], aliases: false)
      @config = ModelFactory.symbolize_keys(@config)
      apply_legacy_overrides!(overrides)
      validate_config!
    end

    def run(train_path:, validation_path:, test_path: nil)
      data_preparation_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      train_data = Dataset.load(train_path)
      validation_data = Dataset.load(validation_path)
      test_data = test_path && Dataset.load(test_path)

      # Build vocabulary from training text only to avoid validation/test leakage.
      tokenizer_config = @config[:tokenizer] || {}
      @tokenizer = Tokenizer.new.build(train_data.texts,
        type: tokenizer_config[:type] || :word,
        min_frequency: tokenizer_config[:min_frequency] || 1,
        max_vocab_size: tokenizer_config[:max_vocab_size])
      tokenizer_unknown_statistics = {
        train: @tokenizer.unknown_token_statistics(train_data.texts),
        validation: @tokenizer.unknown_token_statistics(validation_data.texts),
        test: test_data && @tokenizer.unknown_token_statistics(test_data.texts)
      }
      tokenizer_unknown_rates = tokenizer_unknown_statistics.transform_values do |statistics|
        statistics && statistics[:unknown_token_rate]
      end
      encoder = ConversationEncoder.new(tokenizer: @tokenizer)
      instruction_finetuning = (@config[:training][:objective] || "language_modeling").to_s == "instruction_finetuning"
      train_sequences = instruction_finetuning ? encoder.encode_dataset_with_target_masks(train_data) : encoder.encode_dataset(train_data)
      validation_sequences = instruction_finetuning ? encoder.encode_dataset_with_target_masks(validation_data) : encoder.encode_dataset(validation_data)
      test_sequences = test_data && (instruction_finetuning ? encoder.encode_dataset_with_target_masks(test_data) : encoder.encode_dataset(test_data))
      plain_validation_sequences = instruction_finetuning ? encoder.encode_dataset(validation_data) : validation_sequences
      plain_test_sequences = instruction_finetuning && test_data ? encoder.encode_dataset(test_data) : test_sequences
      plain_train_sequences = instruction_finetuning ? encoder.encode_dataset(train_data) : train_sequences
      all_sequences = plain_train_sequences + plain_validation_sequences + (plain_test_sequences || [])
      longest = all_sequences.map(&:length).max
      if longest > @config[:architecture][:context_length]
        raise ArgumentError, "context_length #{@config[:architecture][:context_length]} is shorter than the longest encoded sequence (#{longest})"
      end
      data_preparation_seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC) - data_preparation_started

      @model = build_model
      loss = LanguageModelLoss.new(ignore_index: @tokenizer.token_to_id["<PAD>"])
      evaluator = Evaluation.new(model: @model, loss_function: loss)
      before = evaluator.evaluate(plain_train_sequences)
      validation_before = evaluator.evaluate(plain_validation_sequences)
      train_assistant_only_before = instruction_finetuning ? evaluator.evaluate(train_sequences) : nil
      validation_assistant_only_before = instruction_finetuning ? evaluator.evaluate(validation_sequences) : nil

      training = @config[:training]
      optimizer = build_optimizer(training)
      scheduler_config = training[:scheduler] || { type: "constant" }
      scheduler = LearningRateScheduler.new(type: scheduler_config[:type] || scheduler_config["type"] || "constant",
        initial_rate: training[:learning_rate], epochs: training[:epochs],
        decay_rate: scheduler_config[:decay_rate] || scheduler_config["decay_rate"] || 0.95,
        minimum_rate: scheduler_config[:minimum_rate] || scheduler_config["minimum_rate"] || 0.0)
      trainer = Trainer.new(model: @model, loss_function: loss,
                            optimizer: optimizer,
                            scheduler: scheduler,
                            epochs: training[:epochs],
                            batch_size: training[:batch_size],
                            seed: training[:seed])
      @training_history = trainer.fit(train_sequences, validation_sequences: validation_sequences)

      after = evaluator.evaluate(plain_train_sequences)
      validation_after = evaluator.evaluate(plain_validation_sequences)
      test_after = plain_test_sequences && evaluator.evaluate(plain_test_sequences)
      train_assistant_only_after = instruction_finetuning ? evaluator.evaluate(train_sequences) : nil
      validation_assistant_only_after = instruction_finetuning ? evaluator.evaluate(validation_sequences) : nil
      test_assistant_only_after = instruction_finetuning && test_sequences ? evaluator.evaluate(test_sequences) : nil
      generator = TextGenerator.new(model: @model, seed: @config[:training][:seed], context_length: @config[:architecture][:context_length])
      first_user_message = validation_data.conversations.first.find { |message| message[:role] == "user" }
      sample_prompt = @tokenizer.encode("<BOS> <USER> #{first_user_message[:content]} <SEP> <ASSISTANT>")
      generated = generator.generate(prompt: sample_prompt, max_new_tokens: 12, strategy: :greedy,
                                     eos_token_id: @tokenizer.token_to_id["<EOS>"])
      generation_baseline = HELD_OUT_GENERATION_PROMPTS.map do |item|
        conversation = item[:conversation]
        prompt_text = ["<BOS>"]
        conversation.each do |message|
          prompt_text << (message[:role] == "user" ? "<USER>" : "<ASSISTANT>")
          prompt_text << message[:content] << "<SEP>"
        end
        prompt_text << "<ASSISTANT>"
        prompt = @tokenizer.encode(prompt_text.join(" "))
        generated_ids = generator.generate(prompt: prompt, max_new_tokens: 12, strategy: :greedy,
                                           eos_token_id: @tokenizer.token_to_id["<EOS>"])
        stop_ids = %w[<EOS> <SEP> <USER> <ASSISTANT> <BOS>].filter_map { |token| @tokenizer.token_to_id[token] }
        response_ids = generated_ids.drop(prompt.length).take_while { |id| !stop_ids.include?(id) }
        response = @tokenizer.decode(response_ids, skip_special_tokens: true).strip
        {
          category: item[:category],
          prompt: conversation.reverse.find { |message| message[:role] == "user" }[:content],
          conversation: conversation,
          response: response,
          empty: response.empty?,
          generated_token_ids: response_ids
        }
      end

      @results = {
        training_objective: instruction_finetuning ? "instruction_finetuning" : "language_modeling",
        vocabulary_size: @tokenizer.vocabulary.length,
        architecture: @model.architecture_summary,
        parameter_count: @model.parameter_count,
        training_examples: train_sequences.length,
        validation_examples: validation_sequences.length,
        test_examples: test_sequences&.length,
        train_before: before,
        train_after: after,
        validation_before: validation_before,
        validation_after: validation_after,
        test_after: test_after,
        train_assistant_only_before: train_assistant_only_before,
        train_assistant_only_after: train_assistant_only_after,
        validation_assistant_only_before: validation_assistant_only_before,
        validation_assistant_only_after: validation_assistant_only_after,
        test_assistant_only_after: test_assistant_only_after,
        generated_token_ids: generated,
        generated_text: @tokenizer.decode(generated, skip_special_tokens: true),
        generation_baseline: {
          seed: @config[:training][:seed],
          max_new_tokens: 12,
          strategy: "greedy",
          prompts: generation_baseline
        },
        epochs: @training_history.length,
        performance: {
          data_preparation_seconds: data_preparation_seconds,
          training: trainer.timings.dup
        },
        tokenizer_statistics: @tokenizer.statistics,
        tokenizer_unknown_rates: tokenizer_unknown_rates,
        tokenizer_unknown_statistics: tokenizer_unknown_statistics,
        dataset_statistics: train_data.statistics,
        dataset_diagnostics: dataset_diagnostics(train_data, @tokenizer)
      }
    end

    private

    def build_optimizer(training)
      options = training[:optimizer] || {}
      type = options[:type] || options["type"] || "sgd"
      case type.to_s.downcase
      when "sgd" then SGD.new(learning_rate: training[:learning_rate])
      when "adam" then Adam.new(learning_rate: training[:learning_rate],
        beta1: options[:beta1] || options["beta1"] || 0.9,
        beta2: options[:beta2] || options["beta2"] || 0.999,
        epsilon: options[:epsilon] || options["epsilon"] || 1e-8)
      when "adamw" then AdamW.new(learning_rate: training[:learning_rate],
        weight_decay: options[:weight_decay] || options["weight_decay"] || 0.01,
        beta1: options[:beta1] || options["beta1"] || 0.9,
        beta2: options[:beta2] || options["beta2"] || 0.999,
        epsilon: options[:epsilon] || options["epsilon"] || 1e-8)
      else raise ArgumentError, "unsupported optimizer: #{type}"
      end
    end


    def dataset_diagnostics(dataset, tokenizer)
      warnings = []
      warnings << "Dataset contains fewer than 10 conversations" if dataset.statistics[:records] < 10
      warnings << "Dataset contains fewer than 100 words" if dataset.statistics[:total_words] < 100
      warnings << "Dataset has a high unknown-token rate" if tokenizer.statistics[:unknown_token_rate] > 0.1
      warnings << "Dataset has low token diversity" if tokenizer.statistics[:unique_tokens] > 0 &&
        tokenizer.statistics[:unique_tokens].to_f / tokenizer.statistics[:token_count] < 0.1
      warnings
    end

    def build_model
      ModelFactory.build(tokenizer: @tokenizer, config: @config)
    end

    def apply_legacy_overrides!(overrides)
      allowed = %i[epochs learning_rate seed batch_size]
      unknown = overrides.keys - allowed
      raise ArgumentError, "unknown experiment options: #{unknown.join(', ')}" unless unknown.empty?

      overrides.each { |key, value| @config[:training][key] = value }
    end

    def validate_config!
      raise ArgumentError, "model type must be decoder_only_transformer" unless
        @config.fetch(:model).fetch(:type) == "decoder_only_transformer"

      tokenizer_type = (@config[:tokenizer] || {}).fetch(:type, "word").to_s
      unless %w[word bpe].include?(tokenizer_type)
        raise ArgumentError, "unsupported tokenizer type: #{tokenizer_type.inspect} (expected word or bpe)"
      end

      architecture = @config.fetch(:architecture)
      training = @config.fetch(:training)
      %i[embedding_dim num_layers num_heads feed_forward_dim context_length].each do |key|
        value = architecture[key]
        raise ArgumentError, "#{key} must be a positive integer" unless value.is_a?(Integer) && value.positive?
      end
      unless (architecture[:embedding_dim] % architecture[:num_heads]).zero?
        raise ArgumentError, "embedding_dim must be divisible by num_heads"
      end
      raise ArgumentError, "epochs must be a positive integer" unless training[:epochs].is_a?(Integer) && training[:epochs].positive?
      raise ArgumentError, "batch_size must be a positive integer" unless training[:batch_size].is_a?(Integer) && training[:batch_size].positive?
      raise ArgumentError, "seed must be an integer" unless training[:seed].is_a?(Integer)
      value = training[:learning_rate]
      unless value.is_a?(Numeric) && value.positive? && value.finite?
        raise ArgumentError, "learning_rate must be positive and finite"
      end
    end
  end
end
