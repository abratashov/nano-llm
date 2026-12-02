# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'fileutils'
require 'json'
require 'yaml'
require_relative '../../lib/cli/build_model'
require_relative '../../lib/runtime/model_runtime'
require_relative '../../lib/runtime/text_generator'
require_relative '../../lib/data/dataset'

class ModelRuntimeIntegrationTest < Minitest::Test
  def setup
    @root = Dir.mktmpdir('nano-llm-runtime-')
    prepare_artifact
  end

  def prepare_artifact
    source = File.expand_path('../../artefacts/nano-llm-plato', __dir__)
    destination = File.join(@root, 'artefacts', 'nano-llm-plato')
    FileUtils.mkdir_p(destination)
    FileUtils.cp(File.join(source, 'config.yml'), destination)
    FileUtils.cp_r(File.join(source, 'data'), destination)
    truncate_dataset(destination)
    configure_single_epoch(destination)
    NanoLLM::BuildModel.run('nano-llm-plato', root: @root)
    @results = JSON.parse(File.read(File.join(destination, 'results.json')))
  end

  def truncate_dataset(destination)
    { 'train' => 8, 'validation' => 3, 'test' => 3 }.each do |split, count|
      path = File.join(destination, 'data', "#{split}.yml")
      records = YAML.safe_load_file(path).first(count)
      File.write(path, YAML.dump(records))
    end
  end

  def configure_single_epoch(destination)
    config = NanoLLM::BuildModel.load_config(File.join(destination, 'config.yml'))
    config[:training][:epochs] = 1
    File.write(File.join(destination, 'config.yml'), JSON.pretty_generate(config))
  end

  def teardown
    FileUtils.remove_entry(@root) if @root && File.exist?(@root)
  end

  def test_loaded_runtime_chat_matches_experiment_generation
    runtime = NanoLLM::ModelRuntime.new('nano-llm-plato', root: @root)
    expected = experiment_response(runtime)
    actual = runtime_response(runtime)
    assert_equal expected, actual, "chat loaded from checkpoint should reproduce Experiment's generated response"
  end

  def experiment_response(runtime)
    prompt = runtime_prompt(runtime)
    diagnostic_ids = @results.fetch('generated_token_ids')
    stop_ids = stop_token_ids(runtime)
    response_ids = diagnostic_ids.drop(prompt.length).take_while { |id| !stop_ids.include?(id) }
    runtime.tokenizer.decode(response_ids, skip_special_tokens: true).strip
  end

  def runtime_prompt(runtime)
    text = validation_prompt
    runtime.tokenizer.encode("<BOS> <USER> #{text} <SEP> <ASSISTANT>")
  end

  def validation_prompt
    path = File.join(@root, 'artefacts/nano-llm-plato/data/validation.yml')
    NanoLLM::Dataset.load(path).conversations.first.find { |message| message[:role] == 'user' }[:content]
  end

  def stop_token_ids(runtime)
    %w[<EOS> <SEP> <USER> <ASSISTANT> <BOS>].filter_map do |token|
      runtime.tokenizer.token_to_id[token]
    end
  end

  def runtime_response(runtime)
    generator = NanoLLM::TextGenerator.new(
      model: runtime.model,
      context_length: runtime.config.fetch(:architecture).fetch(:context_length),
      seed: runtime.config.fetch(:training).fetch(:seed)
    )
    session = NanoLLM::ChatSession.new(
      tokenizer: runtime.tokenizer, generator: generator,
      context_length: runtime.config.fetch(:architecture).fetch(:context_length), max_new_tokens: 12
    )
    session.reply(validation_prompt)
  end
end
