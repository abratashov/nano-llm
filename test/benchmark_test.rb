require "minitest/autorun"
require "tmpdir"
require "yaml"
require_relative "../lib/benchmark"

class BenchmarkTest < Minitest::Test
  class FakeTokenizer
    attr_reader :token_to_id
    def initialize
      @token_to_id = { "<PAD>" => 0, "<EOS>" => 3 }
    end
    def encode(text)
      text.split.map { |token| token == "<EOS>" ? 3 : (token.hash.abs % 3) + 1 }
    end
    def tokenize(text)
      encode(text)
    end
  end

  class FakeModel
    def vocab_size; 4; end
    def forward(tokens); Array.new(tokens.length) { [0.0, 0.0, 1.0, 0.0] }; end
    def architecture_summary; { type: "fake", vocab_size: 4 }; end
    def parameter_count; 10; end
  end

  class FakeRuntime
    attr_reader :model, :tokenizer, :config, :model_name
    def initialize
      @model, @tokenizer, @model_name = FakeModel.new, FakeTokenizer.new, "fake"
      @config = { architecture: { context_length: 16 } }
    end
  end

  def test_benchmark_returns_evaluation_generation_and_model_metrics
    Dir.mktmpdir do |dir|
      dataset_path = File.join(dir, "test.yml")
      File.write(dataset_path, YAML.dump([{ "id" => "one", "messages" => [
        { "role" => "user", "content" => "hello" },
        { "role" => "assistant", "content" => "world" }
      ] }]))
      result = NanoLLM::Benchmark.new(runtime: FakeRuntime.new, max_new_tokens: 2).run(dataset_path: dataset_path)
      assert_equal "nano-llm", result[:benchmark]
      assert_equal 1, result[:dataset_examples]
      assert result[:metrics][:perplexity].positive?
      assert_equal "all_token", result[:metrics][:metric_scope]
      assert_equal "assistant_only", result[:assistant_only_metrics][:metric_scope]
      assert_operator result[:assistant_only_metrics][:target_tokens], :>, 0
      assert_equal 2, result[:performance][:generated_tokens]
      assert_equal 10, result[:parameter_count]
      assert result.key?(:memory_rss_kb)
    end
  end

  def test_rejects_invalid_generation_length
    assert_raises(ArgumentError) { NanoLLM::Benchmark.new(runtime: FakeRuntime.new, max_new_tokens: 0) }
  end
end
