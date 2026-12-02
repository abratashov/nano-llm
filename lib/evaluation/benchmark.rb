# frozen_string_literal: true

require 'json'
require 'time'
require 'benchmark'
require_relative '../runtime/model_runtime'
require_relative '../data/dataset'
require_relative '../data/conversation_encoder'
require_relative 'evaluation'
require_relative '../training/language_model_loss'
require_relative '../runtime/text_generator'

module NanoLLM
  module ProcessMetrics
    def self.memory_rss_kb
      status = '/proc/self/status'
      return nil unless File.file?(status)

      line = File.readlines(status).find { |entry| entry.start_with?('VmRSS:') }
      line && line.split[1].to_i
    rescue SystemCallError
      nil
    end
  end

  class Benchmark
    def initialize(runtime:, max_new_tokens: 16, seed: 42)
      validate_runtime!(runtime)
      validate_max_new_tokens!(max_new_tokens)
      @runtime = runtime
      @max_new_tokens = max_new_tokens
      @seed = seed
    end

    def run(dataset_path:)
      dataset = Dataset.load(dataset_path)
      metrics = evaluate(dataset)
      generation = benchmark_generation(dataset)
      benchmark_result(dataset_path, dataset, metrics, generation)
    end

    private

    def validate_runtime!(runtime)
      valid = %i[model tokenizer config].all? { |method| runtime.respond_to?(method) }
      raise ArgumentError, 'runtime must provide model, tokenizer, and config' unless valid
    end

    def validate_max_new_tokens!(max_new_tokens)
      valid = max_new_tokens.is_a?(Integer) && max_new_tokens.positive?
      raise ArgumentError, 'max_new_tokens must be a positive integer' unless valid
    end

    def evaluate(dataset)
      evaluation_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      results = evaluate_sequences(dataset)
      results[:evaluation_seconds] = Process.clock_gettime(Process::CLOCK_MONOTONIC) - evaluation_started
      results
    end

    def evaluate_sequences(dataset)
      encoder = ConversationEncoder.new(tokenizer: @runtime.tokenizer)
      loss = LanguageModelLoss.new(ignore_index: @runtime.tokenizer.token_to_id['<PAD>'])
      evaluation = Evaluation.new(model: @runtime.model, loss_function: loss)
      sequences = encoder.encode_dataset(dataset)
      assistant_sequences = encoder.encode_dataset_with_target_masks(dataset)
      {
        metrics: evaluation.evaluate(sequences),
        assistant_only_metrics: evaluation.evaluate(assistant_sequences)
      }
    end

    def benchmark_generation(dataset)
      generator = TextGenerator.new(model: @runtime.model, seed: @seed,
                                    context_length: @runtime.config.fetch(:architecture).fetch(:context_length))
      prompts = user_prompts(dataset)
      results = prompts.map { |message| benchmark_prompt(generator, message) }
      {
        generation_seconds: results.sum { |result| result[:seconds] },
        generated_tokens: results.sum { |result| result[:tokens] },
        generation_samples: prompts.length
      }
    end

    def user_prompts(dataset)
      dataset.conversations.filter_map do |conversation|
        conversation.find { |message| message[:role] == 'user' }
      end.first(5)
    end

    def benchmark_prompt(generator, message)
      prompt = @runtime.tokenizer.encode("<BOS> <USER> #{message[:content]} <SEP> <ASSISTANT>")
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      generated = generator.generate(prompt: prompt, max_new_tokens: @max_new_tokens, strategy: :greedy,
                                     eos_token_id: @runtime.tokenizer.token_to_id['<EOS>'])
      seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
      { seconds: seconds, tokens: [generated.length - prompt.length, 0].max }
    end

    def benchmark_result(dataset_path, dataset, metrics, generation)
      benchmark_metadata(dataset_path, dataset)
        .merge(
          metrics: metrics[:metrics],
          assistant_only_metrics: metrics[:assistant_only_metrics],
          performance: performance_metrics(metrics, generation)
        )
        .merge(model_metadata)
    end

    def benchmark_metadata(dataset_path, dataset)
      {
        benchmark: 'nano-llm',
        timestamp: Time.now.utc.iso8601,
        model_name: @runtime.model_name,
        dataset: File.basename(dataset_path),
        dataset_examples: dataset.records.length
      }
    end

    def model_metadata
      {
        architecture: @runtime.model.architecture_summary,
        parameter_count: @runtime.model.parameter_count,
        memory_rss_kb: ProcessMetrics.memory_rss_kb
      }
    end

    def performance_metrics(metrics, generation)
      generation_seconds = generation[:generation_seconds]
      {
        evaluation_seconds: metrics[:evaluation_seconds],
        generation_seconds: generation_seconds,
        generated_tokens: generation[:generated_tokens],
        tokens_per_second: generation_seconds.positive? ? generation[:generated_tokens] / generation_seconds : 0.0,
        generation_samples: generation[:generation_samples]
      }
    end
  end
end
