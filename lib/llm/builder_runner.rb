# frozen_string_literal: true

module NanoLLM
  module LLMBuilderDataPreparation
    private

    def prepare_data(train_path, validation_path, test_path)
      started_at = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      data = {
        train: Dataset.load(train_path),
        validation: Dataset.load(validation_path),
        test: test_path && Dataset.load(test_path)
      }
      @tokenizer = build_tokenizer(data[:train])
      encoded = encode_data(data)
      validate_context_length!(encoded)
      encoded.merge(data: data, **tokenizer_statistics(data), data_preparation_seconds: elapsed_since(started_at))
    end

    def tokenizer_statistics(data)
      statistics = {
        train: @tokenizer.unknown_token_statistics(data[:train].texts),
        validation: @tokenizer.unknown_token_statistics(data[:validation].texts),
        test: data[:test] && @tokenizer.unknown_token_statistics(data[:test].texts)
      }
      rates = statistics.transform_values { |value| value && value[:unknown_token_rate] }
      { tokenizer_unknown_statistics: statistics, tokenizer_unknown_rates: rates }
    end

    def build_tokenizer(train_data)
      settings = @config[:tokenizer] || {}
      Tokenizer.new.build(
        train_data.texts,
        type: settings[:type] || :word,
        min_frequency: settings[:min_frequency] || 1,
        max_vocab_size: settings[:max_vocab_size]
      )
    end

    def encode_data(data)
      instruction_finetuning = instruction_finetuning?
      encoder = ConversationEncoder.new(tokenizer: @tokenizer)
      {
        instruction_finetuning: instruction_finetuning,
        **dataset_sequence_fields(encoder, data, instruction_finetuning)
      }
    end

    def dataset_sequence_fields(encoder, data, instruction_finetuning)
      {
        train_sequences: encode_dataset(encoder, data[:train], instruction_finetuning),
        validation_sequences: encode_dataset(encoder, data[:validation], instruction_finetuning),
        test_sequences: data[:test] && encode_dataset(encoder, data[:test], instruction_finetuning),
        plain_train_sequences: encode_plain_dataset(encoder, data[:train], instruction_finetuning),
        plain_validation_sequences: encode_plain_dataset(encoder, data[:validation], instruction_finetuning),
        plain_test_sequences: plain_test_sequences(encoder, data[:test], instruction_finetuning)
      }
    end

    def instruction_finetuning?
      (@config[:training][:objective] || 'language_modeling').to_s == 'instruction_finetuning'
    end

    def encode_dataset(encoder, dataset, instruction_finetuning)
      return encoder.encode_dataset_with_target_masks(dataset) if instruction_finetuning

      encoder.encode_dataset(dataset)
    end

    def encode_plain_dataset(encoder, dataset, instruction_finetuning)
      return encoder.encode_dataset(dataset) if instruction_finetuning

      encode_dataset(encoder, dataset, false)
    end

    def plain_test_sequences(encoder, test_data, instruction_finetuning)
      return unless test_data
      return encoder.encode_dataset(test_data) if instruction_finetuning

      encode_dataset(encoder, test_data, false)
    end

    def validate_context_length!(encoded)
      all_sequences = encoded[:plain_train_sequences] + encoded[:plain_validation_sequences] +
                      (encoded[:plain_test_sequences] || [])
      longest = all_sequences.map(&:length).max
      context_length = @config[:architecture][:context_length]
      return unless longest > context_length

      raise ArgumentError,
            "context_length #{context_length} is shorter than the longest encoded sequence (#{longest})"
    end

    def elapsed_since(started_at)
      Process.clock_gettime(Process::CLOCK_MONOTONIC) - started_at
    end
  end

  module LLMBuilderOptimizerConstruction
    private

    def build_scheduler(training)
      settings = training[:scheduler] || { type: 'constant' }
      LearningRateScheduler.new(
        type: scheduler_setting(settings, :type, 'constant'),
        initial_rate: training[:learning_rate],
        epochs: training[:epochs],
        decay_rate: scheduler_setting(settings, :decay_rate, 0.95),
        minimum_rate: scheduler_setting(settings, :minimum_rate, 0.0)
      )
    end

    def scheduler_setting(settings, key, fallback)
      settings[key] || settings[key.to_s] || fallback
    end

    def build_optimizer(training)
      settings = training[:optimizer] || {}
      type = (settings[:type] || settings['type'] || 'sgd').to_s.downcase
      return SGD.new(learning_rate: training[:learning_rate]) if type == 'sgd'
      return build_adam(training, settings) if type == 'adam'
      return build_adamw(training, settings) if type == 'adamw'

      raise ArgumentError, "unsupported optimizer: #{type}"
    end

    def build_adam(training, settings)
      Adam.new(learning_rate: training[:learning_rate], **adam_options(settings))
    end

    def build_adamw(training, settings)
      options = adam_options(settings)
      AdamW.new(
        learning_rate: training[:learning_rate],
        weight_decay: setting(settings, :weight_decay, 0.01),
        **options
      )
    end

    def adam_options(settings)
      {
        beta1: setting(settings, :beta1, 0.9),
        beta2: setting(settings, :beta2, 0.999),
        epsilon: setting(settings, :epsilon, 1e-8)
      }
    end

    def setting(settings, key, fallback)
      settings[key] || settings[key.to_s] || fallback
    end
  end

  module LLMBuilderTrainingOperations
    private

    def run_training(data)
      loss, evaluator = prepare_training_model
      before = evaluation_metrics(data, evaluator)
      trainer = build_trainer(loss)
      @training_history = fit_model(trainer, data)
      after = evaluation_metrics(data, evaluator, include_test: true)
      assemble_training_metrics(before, after, trainer)
    end

    def prepare_training_model
      @model = ModelFactory.build(tokenizer: @tokenizer, config: @config)
      loss = LanguageModelLoss.new(ignore_index: @tokenizer.token_to_id['<PAD>'])
      [loss, Evaluation.new(model: @model, loss_function: loss)]
    end

    def fit_model(trainer, data)
      trainer.fit(data[:train_sequences], validation_sequences: data[:validation_sequences])
    end

    def evaluation_metrics(data, evaluator, include_test: false)
      metrics = {
        train: evaluator.evaluate(data[:plain_train_sequences]),
        validation: evaluator.evaluate(data[:plain_validation_sequences]),
        train_assistant_only: assistant_only_metrics(evaluator, data, :train_sequences),
        validation_assistant_only: assistant_only_metrics(evaluator, data, :validation_sequences)
      }
      add_test_metrics(metrics, data, evaluator) if include_test
      metrics
    end

    def add_test_metrics(metrics, data, evaluator)
      metrics[:test] = evaluator.evaluate(data[:plain_test_sequences]) if data[:plain_test_sequences]
      metrics[:test_assistant_only] = assistant_only_metrics(evaluator, data, :test_sequences)
    end

    def assistant_only_metrics(evaluator, data, key)
      return unless data[:instruction_finetuning]
      return unless data[key]

      evaluator.evaluate(data[key])
    end

    def build_trainer(loss)
      settings = @config[:training]
      Trainer.new(model: @model, loss_function: loss, **trainer_options(settings))
    end

    def trainer_options(settings)
      {
        optimizer: build_optimizer(settings),
        scheduler: build_scheduler(settings),
        epochs: settings[:epochs],
        batch_size: settings[:batch_size],
        seed: settings[:seed]
      }
    end

    def assemble_training_metrics(before, after, trainer)
      {
        **core_training_metrics(before, after),
        **assistant_training_metrics(before, after),
        trainer: trainer
      }
    end

    def core_training_metrics(before, after)
      {
        train_before: before[:train],
        validation_before: before[:validation],
        train_after: after[:train],
        validation_after: after[:validation],
        test_after: after[:test]
      }
    end

    def assistant_training_metrics(before, after)
      {
        train_assistant_only_before: before[:train_assistant_only],
        validation_assistant_only_before: before[:validation_assistant_only],
        train_assistant_only_after: after[:train_assistant_only],
        validation_assistant_only_after: after[:validation_assistant_only],
        test_assistant_only_after: after[:test_assistant_only]
      }
    end
  end

  module LLMBuilderGenerationOperations
    private

    def run_generation(data)
      generator = text_generator
      {
        generated: generate_sample(generator, data[:data][:validation]),
        baseline: generate_baseline(generator)
      }
    end

    def text_generator
      TextGenerator.new(
        model: @model,
        seed: @config[:training][:seed],
        context_length: @config[:architecture][:context_length]
      )
    end

    def generate_sample(generator, validation_data)
      first_user = validation_data.conversations.first.find { |message| message[:role] == 'user' }
      prompt = @tokenizer.encode("<BOS> <USER> #{first_user[:content]} <SEP> <ASSISTANT>")
      generator.generate(
        prompt: prompt,
        max_new_tokens: 12,
        strategy: :greedy,
        eos_token_id: @tokenizer.token_to_id['<EOS>']
      )
    end

    def generate_baseline(generator)
      LLMBuilder::HELD_OUT_GENERATION_PROMPTS.map do |item|
        generate_baseline_item(generator, item)
      end
    end

    def generate_baseline_item(generator, item)
      conversation = item[:conversation]
      prompt = baseline_prompt(conversation)
      generated_ids = generator.generate(
        prompt: prompt,
        max_new_tokens: 12,
        strategy: :greedy,
        eos_token_id: @tokenizer.token_to_id['<EOS>']
      )
      response_ids = baseline_response_ids(generated_ids, prompt.length)
      baseline_result(item, conversation, response_ids)
    end

    def baseline_prompt(conversation)
      tokens = ['<BOS>']
      conversation.each do |message|
        tokens << (message[:role] == 'user' ? '<USER>' : '<ASSISTANT>')
        tokens << message[:content] << '<SEP>'
      end
      tokens << '<ASSISTANT>'
      @tokenizer.encode(tokens.join(' '))
    end

    def baseline_response_ids(generated_ids, prompt_length)
      stop_ids = %w[<EOS> <SEP> <USER> <ASSISTANT> <BOS>].filter_map { |token| @tokenizer.token_to_id[token] }
      generated_ids.drop(prompt_length).take_while { |id| !stop_ids.include?(id) }
    end

    def baseline_result(item, conversation, response_ids)
      response = @tokenizer.decode(response_ids, skip_special_tokens: true).strip
      {
        category: item[:category],
        prompt: conversation.rfind { |message| message[:role] == 'user' }[:content],
        conversation: conversation,
        response: response,
        empty: response.empty?,
        generated_token_ids: response_ids
      }
    end
  end

  module LLMBuilderResultsAssembly
    private

    def assemble_results(data, training_metrics, generation)
      {
        **model_result_metrics(data),
        **dataset_result_metrics(data, data[:data][:train]),
        **training_result_metrics(training_metrics),
        **generation_result_metrics(generation),
        **tokenizer_result_metrics(data),
        performance: performance_metrics(data, training_metrics[:trainer])
      }
    end

    def model_result_metrics(data)
      {
        training_objective: objective_name(data),
        vocabulary_size: @tokenizer.vocabulary.length,
        architecture: @model.architecture_summary,
        parameter_count: @model.parameter_count,
        epochs: @training_history.length
      }
    end

    def tokenizer_result_metrics(data)
      {
        tokenizer_statistics: @tokenizer.statistics,
        tokenizer_unknown_rates: data[:tokenizer_unknown_rates],
        tokenizer_unknown_statistics: data[:tokenizer_unknown_statistics]
      }
    end

    def dataset_result_metrics(data, dataset)
      {
        training_examples: data[:train_sequences].length,
        validation_examples: data[:validation_sequences].length,
        test_examples: data[:test_sequences]&.length,
        dataset_statistics: dataset.statistics,
        dataset_diagnostics: dataset_diagnostics(dataset)
      }
    end

    def training_result_metrics(metrics)
      {
        train_before: metrics[:train_before],
        train_after: metrics[:train_after],
        validation_before: metrics[:validation_before],
        validation_after: metrics[:validation_after],
        test_after: metrics[:test_after],
        **assistant_result_metrics(metrics)
      }
    end

    def assistant_result_metrics(metrics)
      {
        train_assistant_only_before: metrics[:train_assistant_only_before],
        train_assistant_only_after: metrics[:train_assistant_only_after],
        validation_assistant_only_before: metrics[:validation_assistant_only_before],
        validation_assistant_only_after: metrics[:validation_assistant_only_after],
        test_assistant_only_after: metrics[:test_assistant_only_after]
      }
    end

    def generation_result_metrics(generation)
      {
        generated_token_ids: generation[:generated],
        generated_text: @tokenizer.decode(generation[:generated], skip_special_tokens: true),
        generation_baseline: generation_baseline_data(generation[:baseline])
      }
    end

    def objective_name(data)
      data[:instruction_finetuning] ? 'instruction_finetuning' : 'language_modeling'
    end

    def generation_baseline_data(prompts)
      {
        seed: @config[:training][:seed],
        max_new_tokens: 12,
        strategy: 'greedy',
        prompts: prompts
      }
    end

    def performance_metrics(data, trainer)
      {
        data_preparation_seconds: data[:data_preparation_seconds],
        training: trainer.timings.dup
      }
    end

    def dataset_diagnostics(dataset)
      warnings = []
      warnings << 'Dataset contains fewer than 10 conversations' if dataset.statistics[:records] < 10
      warnings << 'Dataset contains fewer than 100 words' if dataset.statistics[:total_words] < 100
      warnings << 'Dataset has a high unknown-token rate' if @tokenizer.statistics[:unknown_token_rate] > 0.1
      warnings.concat(token_diversity_warning)
    end

    def token_diversity_warning
      statistics = @tokenizer.statistics
      low_diversity = statistics[:unique_tokens].positive? &&
                      statistics[:unique_tokens].to_f / statistics[:token_count] < 0.1
      low_diversity ? ['Dataset has low token diversity'] : []
    end
  end

  module LLMBuilderConfiguration
    private

    def validate_config!
      validate_model_type!
      validate_tokenizer_type!
      validate_architecture!
      validate_training!
    end

    def validate_model_type!
      return if @config.fetch(:model).fetch(:type) == 'decoder_only_transformer'

      raise ArgumentError, 'model type must be decoder_only_transformer'
    end

    def validate_tokenizer_type!
      type = (@config[:tokenizer] || {}).fetch(:type, 'word').to_s
      return if %w[word bpe].include?(type)

      raise ArgumentError, "unsupported tokenizer type: #{type.inspect} (expected word or bpe)"
    end

    def validate_architecture!
      architecture = @config.fetch(:architecture)
      keys = %i[embedding_dim num_layers num_heads feed_forward_dim context_length]
      keys.each { |key| validate_positive_integer!(architecture[key], key) }
      return if (architecture[:embedding_dim] % architecture[:num_heads]).zero?

      raise ArgumentError, 'embedding_dim must be divisible by num_heads'
    end

    def validate_training!
      training = @config.fetch(:training)
      validate_positive_integer!(training[:epochs], :epochs)
      validate_positive_integer!(training[:batch_size], :batch_size)
      raise ArgumentError, 'seed must be an integer' unless training[:seed].is_a?(Integer)

      rate = training[:learning_rate]
      return if rate.is_a?(Numeric) && rate.positive? && rate.finite?

      raise ArgumentError, 'learning_rate must be positive and finite'
    end

    def validate_positive_integer!(value, name)
      return if value.is_a?(Integer) && value.positive?

      raise ArgumentError, "#{name} must be a positive integer"
    end
  end

  class LLMBuilderRunner
    include LLMBuilderDataPreparation
    include LLMBuilderOptimizerConstruction
    include LLMBuilderTrainingOperations
    include LLMBuilderGenerationOperations
    include LLMBuilderResultsAssembly

    def initialize(config)
      @config = config
    end

    def run(train_path:, validation_path:, test_path: nil)
      data = prepare_data(train_path, validation_path, test_path)
      training_metrics = run_training(data)
      generation = run_generation(data)
      results = assemble_results(data, training_metrics, generation)
      { tokenizer: @tokenizer, model: @model, training_history: @training_history, results: results }
    end
  end
end
