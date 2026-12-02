# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'yaml'
require_relative '../../lib/evaluation/benchmark'

class BenchmarkTest < Minitest::Test
  class FakeTokenizer
    attr_reader :token_to_id

    def initialize
      @token_to_id = { '<PAD>' => 0, '<EOS>' => 3 }
    end

    def encode(text)
      text.split.map { |token| token == '<EOS>' ? 3 : (token.hash.abs % 3) + 1 }
    end

    def tokenize(text)
      encode(text)
    end
  end

  class FakeModel
    def vocab_size = 4
    def forward(tokens) = Array.new(tokens.length) { [0.0, 0.0, 1.0, 0.0] }
    def architecture_summary = { type: 'fake', vocab_size: 4 }
    def parameter_count = 10
  end

  class FakeRuntime
    attr_reader :model, :tokenizer, :config, :model_name

    def initialize
      @model = FakeModel.new
      @tokenizer = FakeTokenizer.new
      @model_name = 'fake'
      @config = { architecture: { context_length: 16 } }
    end
  end

  def test_benchmark_returns_evaluation_generation_and_model_metrics
    Dir.mktmpdir do |dir|
      assert_benchmark_metrics(run_benchmark(dir))
    end
  end

  def run_benchmark(dir)
    dataset_path = File.join(dir, 'test.yml')
    File.write(dataset_path, YAML.dump([benchmark_record]))
    NanoLLM::Benchmark.new(runtime: FakeRuntime.new, max_new_tokens: 2).run(dataset_path: dataset_path)
  end

  def benchmark_record
    {
      'id' => 'one',
      'messages' => [
        { 'role' => 'user', 'content' => 'hello' },
        { 'role' => 'assistant', 'content' => 'world' }
      ]
    }
  end

  def assert_benchmark_metrics(result)
    assert_equal 'nano-llm', result[:benchmark]
    assert_equal 1, result[:dataset_examples]
    assert_evaluation_metrics(result[:metrics])
    assert_assistant_only_metrics(result[:assistant_only_metrics])
    assert_model_metrics(result)
  end

  def assert_evaluation_metrics(metrics)
    assert metrics[:perplexity].positive?
    assert_equal 'all_token', metrics[:metric_scope]
  end

  def assert_model_metrics(result)
    assert_equal 2, result[:performance][:generated_tokens]
    assert_equal 10, result[:parameter_count]
    assert result.key?(:memory_rss_kb)
  end

  def assert_assistant_only_metrics(metrics)
    assert_equal 'assistant_only', metrics[:metric_scope]
    assert_operator metrics[:target_tokens], :>, 0
  end

  def test_rejects_invalid_generation_length
    assert_raises(ArgumentError) { NanoLLM::Benchmark.new(runtime: FakeRuntime.new, max_new_tokens: 0) }
  end
end
