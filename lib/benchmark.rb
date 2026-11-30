require "json"
require "time"
require "benchmark"
require_relative "model_runtime"
require_relative "dataset"
require_relative "conversation_encoder"
require_relative "evaluation"
require_relative "language_model_loss"
require_relative "text_generator"

module NanoLLM
  class Benchmark
    def initialize(runtime:, max_new_tokens: 16, seed: 42)
      raise ArgumentError, "runtime must provide model, tokenizer, and config" unless runtime.respond_to?(:model) && runtime.respond_to?(:tokenizer) && runtime.respond_to?(:config)
      raise ArgumentError, "max_new_tokens must be a positive integer" unless max_new_tokens.is_a?(Integer) && max_new_tokens.positive?
      @runtime, @max_new_tokens, @seed = runtime, max_new_tokens, seed
    end

    def run(dataset_path:)
      dataset = Dataset.load(dataset_path)
      encoder = ConversationEncoder.new(tokenizer: @runtime.tokenizer)
      sequences = encoder.encode_dataset(dataset)
      masked_sequences = encoder.encode_dataset_with_target_masks(dataset)
      loss = LanguageModelLoss.new(ignore_index: @runtime.tokenizer.token_to_id["<PAD>"])
      evaluation = Evaluation.new(model: @runtime.model, loss_function: loss)
      eval_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      metrics = evaluation.evaluate(sequences)
      assistant_only_metrics = evaluation.evaluate(masked_sequences)
      evaluation_seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC) - eval_started

      generator = TextGenerator.new(model: @runtime.model, seed: @seed, context_length: @runtime.config.fetch(:architecture).fetch(:context_length))
      generation_seconds = 0.0
      generated_tokens = 0
      prompts = dataset.conversations.filter_map { |conversation| conversation.find { |message| message[:role] == "user" } }.first(5)
      prompts.each do |message|
        prompt = @runtime.tokenizer.encode("<BOS> <USER> #{message[:content]} <SEP> <ASSISTANT>")
        started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        generated = generator.generate(prompt: prompt, max_new_tokens: @max_new_tokens, strategy: :greedy, eos_token_id: @runtime.tokenizer.token_to_id["<EOS>"])
        generation_seconds += Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
        generated_tokens += [generated.length - prompt.length, 0].max
      end
      architecture = @runtime.model.architecture_summary
      {
        benchmark: "nano-llm",
        timestamp: Time.now.utc.iso8601,
        model_name: @runtime.model_name,
        dataset: File.basename(dataset_path),
        dataset_examples: dataset.records.length,
        metrics: metrics,
        assistant_only_metrics: assistant_only_metrics,
        performance: {
          evaluation_seconds: evaluation_seconds,
          generation_seconds: generation_seconds,
          generated_tokens: generated_tokens,
          tokens_per_second: generation_seconds.positive? ? generated_tokens / generation_seconds : 0.0,
          generation_samples: prompts.length
        },
        architecture: architecture,
        parameter_count: @runtime.model.parameter_count,
        memory_rss_kb: memory_rss_kb
      }
    end

    private

    def memory_rss_kb
      status = "/proc/self/status"
      return nil unless File.file?(status)
      line = File.readlines(status).find { |entry| entry.start_with?("VmRSS:") }
      line && line.split[1].to_i
    rescue SystemCallError
      nil
    end
  end
end
