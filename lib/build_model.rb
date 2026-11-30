require "json"
require "yaml"
require "fileutils"
require_relative "experiment"
require_relative "model_factory"
require_relative "checkpoint"
module NanoLLM
 class BuildModel
  NAME_PATTERN = /\A[a-zA-Z0-9][a-zA-Z0-9._-]*\z/.freeze
  def self.run(model_name, root: File.expand_path("..", __dir__))
   build_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
   validate_name!(model_name)
   model_dir = File.join(root, "artefacts", model_name)
   config_path = File.join(model_dir, "config.yml")
   raise ArgumentError, "model source not found: #{config_path}" unless File.file?(config_path)
   config = load_config(config_path)
   data_dir = File.join(model_dir, "data")
   %w[train.yml validation.yml test.yml].each { |file| raise ArgumentError, "missing dataset: #{File.join(data_dir,file)}" unless File.file?(File.join(data_dir,file)) }
   FileUtils.mkdir_p(model_dir)
   experiment = Experiment.new(config: config)
   results = experiment.run(train_path: File.join(data_dir,"train.yml"), validation_path: File.join(data_dir,"validation.yml"), test_path: File.join(data_dir,"test.yml"))
   artifacts_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
   experiment.tokenizer.save(File.join(model_dir,"tokenizer.json"))
   Checkpoint.save(File.join(model_dir,"checkpoint.json"), model: experiment.model, metadata: { model_name: model_name, epochs: results[:epochs], vocabulary_size: results[:vocabulary_size] })
   File.write(File.join(model_dir,"config.json"), JSON.pretty_generate(config))
   File.write(File.join(model_dir,"results.json"), JSON.pretty_generate(results))
   artifacts_seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC) - artifacts_started
   results[:performance][:artifact_writing_seconds] = artifacts_seconds
   results[:performance][:total_build_seconds] = Process.clock_gettime(Process::CLOCK_MONOTONIC) - build_started
   File.write(File.join(model_dir,"results.json"), JSON.pretty_generate(results))
   total_build_seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC) - build_started
   puts "Built model: #{model_name}"
   puts "Artifacts: #{model_dir}"
   puts "Training loss: #{format('%.4f',results[:train_before][:loss])} -> #{format('%.4f',results[:train_after][:loss])}"
   puts "Build timing (seconds): total=#{format('%.3f', total_build_seconds)}, " \
        "data_preparation=#{format('%.3f', results[:performance][:data_preparation_seconds])}, " \
        "forward=#{format('%.3f', results[:performance][:training][:model_forward_seconds])}, " \
        "backward=#{format('%.3f', results[:performance][:training][:backward_pass_seconds])}, " \
        "optimizer=#{format('%.3f', results[:performance][:training][:optimizer_step_seconds])}, " \
        "gradient_accumulation=#{format('%.3f', results[:performance][:training][:gradient_accumulation_seconds])}, " \
        "training=#{format('%.3f', results[:performance][:training][:training_seconds])}, " \
        "artifact_writing=#{format('%.3f', artifacts_seconds)}"
   model_dir
  end
  def self.load_config(path)
   config = YAML.load_file(path, permitted_classes: [], permitted_symbols: [], aliases: false)
   raise ArgumentError, "model config must be a Hash" unless config.is_a?(Hash)
   ModelFactory.symbolize_keys(config)
  end
  def self.validate_name!(name)
   raise ArgumentError,"invalid model name" unless name.is_a?(String) && NAME_PATTERN.match?(name) && !%w[. ..].include?(name)
  end
 end
end
if $PROGRAM_NAME == __FILE__
 abort "Usage: ruby lib/build_model.rb MODEL_NAME" unless ARGV.length == 1
 NanoLLM::BuildModel.run(ARGV.first)
end
