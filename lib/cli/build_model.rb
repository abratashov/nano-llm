# frozen_string_literal: true

require 'json'
require 'yaml'
require 'fileutils'
require_relative '../experiments/experiment'
require_relative '../nn/model_factory'
require_relative '../runtime/checkpoint'
module NanoLLM
  module BuildModelUtilities
    def load_config(path)
      config = YAML.load_file(path, permitted_classes: [], permitted_symbols: [], aliases: false)
      raise ArgumentError, 'model config must be a Hash' unless config.is_a?(Hash)

      ModelFactory.symbolize_keys(config)
    end

    def validate_name!(name)
      valid_name = name.is_a?(String) && BuildModel::NAME_PATTERN.match?(name) && !%w[. ..].include?(name)
      raise ArgumentError, 'invalid model name' unless valid_name
    end

    def elapsed_since(started_at)
      Process.clock_gettime(Process::CLOCK_MONOTONIC) - started_at
    end

    def format_timing(name, value)
      "#{name}=#{format('%.3f', value)}"
    end
  end

  class BuildModel
    NAME_PATTERN = /\A[a-zA-Z0-9][a-zA-Z0-9._-]*\z/
    extend BuildModelUtilities

    def self.run(model_name, root: File.expand_path('../..', __dir__))
      build_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      validate_name!(model_name)
      model_dir = File.join(root, 'artefacts', model_name)
      validate_model_files!(model_dir)
      config = load_config(File.join(model_dir, 'config.yml'))
      FileUtils.mkdir_p(model_dir)
      results = build_and_persist(model_dir, config, build_started)
      print_summary(model_name, model_dir, results, build_started)
      model_dir
    end

    def self.build_and_persist(model_dir, config, build_started)
      experiment = Experiment.new(config: config)
      results = run_experiment(experiment, model_dir)
      timing = {
        artifacts_started: Process.clock_gettime(Process::CLOCK_MONOTONIC),
        build_started: build_started
      }
      persist_artifacts(experiment, model_dir, config, results, timing)
      results
    end

    def self.validate_model_files!(model_dir)
      config_path = File.join(model_dir, 'config.yml')
      raise ArgumentError, "model source not found: #{config_path}" unless File.file?(config_path)

      data_dir = File.join(model_dir, 'data')
      %w[train.yml validation.yml test.yml].each do |file|
        path = File.join(data_dir, file)
        raise ArgumentError, "missing dataset: #{path}" unless File.file?(path)
      end
    end

    def self.run_experiment(experiment, model_dir)
      data_dir = File.join(model_dir, 'data')
      experiment.run(
        train_path: File.join(data_dir, 'train.yml'),
        validation_path: File.join(data_dir, 'validation.yml'),
        test_path: File.join(data_dir, 'test.yml')
      )
    end

    def self.persist_artifacts(experiment, model_dir, config, results, timing)
      experiment.tokenizer.save(File.join(model_dir, 'tokenizer.json'))
      metadata = {
        model_name: File.basename(model_dir), epochs: results[:epochs], vocabulary_size: results[:vocabulary_size]
      }
      Checkpoint.save(File.join(model_dir, 'checkpoint.json'), model: experiment.model, metadata: metadata)
      write_initial_results(model_dir, config, results)
      record_build_timings(results, timing)
      write_results(model_dir, results)
    end

    def self.write_initial_results(model_dir, config, results)
      File.write(File.join(model_dir, 'config.json'), JSON.pretty_generate(config))
      write_results(model_dir, results)
    end

    def self.write_results(model_dir, results)
      File.write(File.join(model_dir, 'results.json'), JSON.pretty_generate(results))
    end

    def self.record_build_timings(results, timing)
      results[:performance][:artifact_writing_seconds] = elapsed_since(timing[:artifacts_started])
      results[:performance][:total_build_seconds] = elapsed_since(timing[:build_started])
    end

    def self.print_summary(model_name, model_dir, results, build_started)
      print_header(model_name, model_dir)
      print_training_loss(results)
      puts timing_summary(results, elapsed_since(build_started))
    end

    def self.print_header(model_name, model_dir)
      puts "Built model: #{model_name}"
      puts "Artifacts: #{model_dir}"
    end

    def self.print_training_loss(results)
      puts "Training loss: #{format('%.4f', results[:train_before][:loss])} -> " \
           "#{format('%.4f', results[:train_after][:loss])}"
    end

    def self.timing_summary(results, total_seconds)
      "Build timing (seconds): #{format_timing_parts(timing_parts(results, total_seconds))}"
    end

    def self.timing_parts(results, total_seconds)
      {
        total: total_seconds,
        data_preparation: results[:performance][:data_preparation_seconds],
        **training_timing_parts(results),
        artifact_writing: results[:performance][:artifact_writing_seconds]
      }
    end

    def self.training_timing_parts(results)
      timings = results[:performance][:training]
      {
        forward: timings[:model_forward_seconds],
        backward: timings[:backward_pass_seconds],
        optimizer: timings[:optimizer_step_seconds],
        gradient_accumulation: timings[:gradient_accumulation_seconds],
        training: timings[:training_seconds]
      }
    end

    def self.format_timing_parts(parts)
      parts.map { |name, value| format_timing(name, value) }.join(', ')
    end
  end
end
if $PROGRAM_NAME == __FILE__
  abort 'Usage: bin/build MODEL_NAME' unless ARGV.length == 1
  NanoLLM::BuildModel.run(ARGV.first)
end
