require "minitest/autorun"
require "tmpdir"
require "fileutils"
require "json"
require_relative "../lib/build_model"
require_relative "../lib/model_runtime"
require_relative "../lib/text_generator"
require_relative "../lib/dataset"

class ModelRuntimeIntegrationTest < Minitest::Test
  def setup
    @root = Dir.mktmpdir("nano-llm-runtime-")
    source = File.expand_path("../artefacts/nano-llm-m1-text-en", __dir__)
    destination = File.join(@root, "artefacts", "nano-llm-m1-text-en")
    FileUtils.mkdir_p(destination)
    FileUtils.cp(File.join(source, "config.yml"), destination)
    FileUtils.cp_r(File.join(source, "data"), destination)
    NanoLLM::BuildModel.run("nano-llm-m1-text-en", root: @root)
    @results = JSON.parse(File.read(File.join(destination, "results.json")))
  end


  def teardown
    FileUtils.remove_entry(@root) if @root && File.exist?(@root)
  end


  def test_loaded_runtime_chat_matches_experiment_generation
    runtime = NanoLLM::ModelRuntime.new("nano-llm-m1-text-en", root: @root)
    diagnostic_ids = @results.fetch("generated_token_ids")
    prompt_text = NanoLLM::Dataset.load(File.join(@root, "artefacts/nano-llm-m1-text-en/data/validation.yml")).conversations.first.find { |message| message[:role] == "user" }[:content]
    prompt = runtime.tokenizer.encode("<BOS> <USER> #{prompt_text} <SEP> <ASSISTANT>")
    stop_ids = %w[<EOS> <SEP> <USER> <ASSISTANT> <BOS>].filter_map do |token|
      runtime.tokenizer.token_to_id[token]
    end
    expected_ids = diagnostic_ids.drop(prompt.length).take_while do |id|
      !stop_ids.include?(id)
    end
    expected = runtime.tokenizer.decode(expected_ids, skip_special_tokens: true).strip

    generator = NanoLLM::TextGenerator.new(model: runtime.model,
      context_length: runtime.config.fetch(:architecture).fetch(:context_length),
      seed: runtime.config.fetch(:training).fetch(:seed))
    session = NanoLLM::ChatSession.new(tokenizer: runtime.tokenizer, generator: generator,
      context_length: runtime.config.fetch(:architecture).fetch(:context_length), max_new_tokens: 12)
    actual = session.reply(prompt_text)
    assert_equal expected, actual,
      "chat loaded from checkpoint should reproduce Experiment's generated response"
    refute_empty actual, "baseline model should produce a non-empty response for its first validation prompt"
  end
end
