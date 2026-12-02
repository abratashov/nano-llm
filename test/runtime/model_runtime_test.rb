# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'json'
require 'stringio'
require_relative '../../lib/data/tokenizer'
require_relative '../../lib/nn/model_factory'
require_relative '../../lib/runtime/checkpoint'
require_relative '../../lib/runtime/model_runtime'

class ModelRuntimeTest < Minitest::Test
  def make_artifact(root, model_name = 'test-model', config: nil)
    directory = File.join(root, 'artefacts', model_name)
    FileUtils.mkdir_p(directory)
    tokenizer = NanoLLM::Tokenizer.new.build(['hello world', 'hi there'])
    config ||= default_config
    File.write(File.join(directory, 'config.json'), JSON.pretty_generate(config))
    File.write(File.join(directory, 'config.yml'), JSON.pretty_generate(config))
    model = NanoLLM::ModelFactory.build(tokenizer: tokenizer, config: config)
    tokenizer.save(File.join(directory, 'tokenizer.json'))

    NanoLLM::Checkpoint.save(File.join(directory, 'checkpoint.json'), model: model, metadata: {})
    directory
  end

  def default_config
    {
      model: { type: 'decoder_only_transformer' },
      architecture: { embedding_dim: 8, num_layers: 1, num_heads: 2, feed_forward_dim: 16, context_length: 64 },
      training: { epochs: 2, learning_rate: 0.01, seed: 42 }
    }
  end

  def test_loads_saved_model_and_runs_generation
    Dir.mktmpdir do |root|
      make_artifact(root)
      runtime = NanoLLM::ModelRuntime.new('test-model', root: root)
      ids = runtime.tokenizer.encode('hello')
      output = runtime.model.forward(ids)
      assert_equal runtime.tokenizer.vocabulary.length, output.last.length
      assert_equal 'test-model', runtime.model_name
    end
  end

  def test_missing_model_has_build_hint
    Dir.mktmpdir do |root|
      error = assert_raises(ArgumentError) { NanoLLM::ModelRuntime.new('missing', root: root) }
      assert_match(%r{bin/build missing}, error.message)
    end
  end

  def test_rejects_path_traversal_model_names
    Dir.mktmpdir do |root|
      assert_raises(ArgumentError) { NanoLLM::ModelRuntime.new('../outside', root: root) }
    end
  end

  def test_chat_uses_training_examples_when_retrieval_is_enabled
    Dir.mktmpdir do |root|
      prepare_retrieval_artifact(root)
      runtime = NanoLLM::ModelRuntime.new('test-model', root: root)
      output = StringIO.new
      runtime.chat(input: StringIO.new("what is soul?\n/exit\n"), output: output, retrieval: true)
      assert_includes output.string, "Assistant> The soul is central to a person's life and reason."
    end
  end

  def prepare_retrieval_artifact(root)
    directory = make_artifact(root, config: retrieval_config)
    remove_chat_config(directory)
    write_training_example(directory)
  end

  def retrieval_config
    default_config.merge(
      chat: {
        retrieval: { minimum_similarity: 0.8 },
        fallback_response: 'Could you name a specific idea?'
      }
    )
  end

  def remove_chat_config(directory)
    path = File.join(directory, 'config.json')
    config = JSON.parse(File.read(path))
    config.delete('chat')
    File.write(path, JSON.pretty_generate(config))
  end

  def write_training_example(directory)
    data_directory = File.join(directory, 'data')
    FileUtils.mkdir_p(data_directory)
    File.write(File.join(data_directory, 'train.yml'), training_example)
  end

  def training_example
    <<~YAML
      - id: soul
        messages:
        - role: user
          content: What is the soul?
        - role: assistant
          content: The soul is central to a person's life and reason.
    YAML
  end
end
