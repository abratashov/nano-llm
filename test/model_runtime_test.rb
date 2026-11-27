require "minitest/autorun"
require "tmpdir"
require "json"
require_relative "../lib/tokenizer"
require_relative "../lib/model_factory"
require_relative "../lib/checkpoint"
require_relative "../lib/model_runtime"

class ModelRuntimeTest < Minitest::Test
  def make_artifact(root, model_name = "test-model")
    directory = File.join(root, "artefacts", model_name)
    FileUtils.mkdir_p(directory)
    tokenizer = NanoLLM::Tokenizer.new.build(["hello world", "hi there"])
    config = { model: { type: "decoder_only_transformer" },
      architecture: { embedding_dim: 8, num_layers: 1, num_heads: 2, feed_forward_dim: 16, context_length: 64 },
      training: { epochs: 2, learning_rate: 0.01, seed: 42 } }
    File.write(File.join(directory, "config.json"), JSON.pretty_generate(config))
    File.write(File.join(directory, "config.yml"), config.to_yaml)
    model = NanoLLM::ModelFactory.build(tokenizer: tokenizer, config: config)
    tokenizer.save(File.join(directory, "tokenizer.json"))
    
    NanoLLM::Checkpoint.save(File.join(directory, "checkpoint.json"), model: model, metadata: {})
    directory
  end

  def test_loads_saved_model_and_runs_generation
    Dir.mktmpdir do |root|
      make_artifact(root)
      runtime = NanoLLM::ModelRuntime.new("test-model", root: root)
      ids = runtime.tokenizer.encode("hello")
      output = runtime.model.forward(ids)
      assert_equal runtime.tokenizer.vocabulary.length, output.last.length
      assert_equal "test-model", runtime.model_name
    end
  end

  def test_missing_model_has_build_hint
    Dir.mktmpdir do |root|
      error = assert_raises(ArgumentError) { NanoLLM::ModelRuntime.new("missing", root: root) }
      assert_match(/bin\/build missing/, error.message)
    end
  end

  def test_rejects_path_traversal_model_names
    Dir.mktmpdir do |root|
      assert_raises(ArgumentError) { NanoLLM::ModelRuntime.new("../outside", root: root) }
    end
  end
end
