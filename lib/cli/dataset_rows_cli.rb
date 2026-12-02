# frozen_string_literal: true

require 'fileutils'
require_relative '../data/dataset'

module NanoLLM
  module DatasetRowsCLI
    MODEL_NAME_PATTERN = /\A[a-zA-Z0-9][a-zA-Z0-9._-]*\z/
    SPLITS = %w[train test validation].freeze

    def self.export_model_rows(model_name, root: File.expand_path('../..', __dir__))
      validate_model_name!(model_name)
      data_dir = File.join(root, 'artefacts', model_name, 'data')
      datasets = load_datasets(data_dir)
      export_dir = File.join(root, 'artefacts', model_name, 'export')
      FileUtils.mkdir_p(export_dir)
      SPLITS.map { |split| export_split(export_dir, split, datasets.fetch(split)) }
    end

    def self.validate_model_name!(model_name)
      valid = model_name.is_a?(String) && MODEL_NAME_PATTERN.match?(model_name) && !%w[. ..].include?(model_name)
      raise ArgumentError, 'invalid model name' unless valid
    end

    def self.load_datasets(data_dir)
      SPLITS.to_h do |split|
        path = File.join(data_dir, "#{split}.yml")
        raise ArgumentError, "missing dataset: #{path}" unless File.file?(path)

        [split, Dataset.load(path)]
      end
    end

    def self.export_split(export_dir, split, dataset)
      rows = dataset.records.flat_map { |record| export_record(record) }
      path = File.join(export_dir, "#{split}.txt")
      File.write(path, rows.empty? ? '' : "#{rows.join("\n")}\n")
      path
    end

    def self.export_record(record)
      record[:messages].each_slice(2).map do |user_message, assistant_message|
        "#{record[:id]} | #{user_message[:content]} | #{assistant_message[:content]}"
      end
    end
  end
end

if $PROGRAM_NAME == __FILE__
  abort 'Usage: bin/data_export MODEL_NAME' unless ARGV.length == 1

  begin
    NanoLLM::DatasetRowsCLI.export_model_rows(ARGV.first).each do |path|
      puts "Exported: #{path}"
    end
  rescue ArgumentError => e
    abort e.message
  end
end
