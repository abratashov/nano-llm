require "fileutils"
require_relative "dataset"

module NanoLLM
  module DatasetRowsCLI
    MODEL_NAME_PATTERN = /\A[a-zA-Z0-9][a-zA-Z0-9._-]*\z/.freeze
    SPLITS = %w[train test validation].freeze

    def self.export_model_rows(model_name, root: File.expand_path("..", __dir__))
      unless model_name.is_a?(String) && MODEL_NAME_PATTERN.match?(model_name) && !%w[. ..].include?(model_name)
        raise ArgumentError, "invalid model name"
      end

      data_dir = File.join(root, "artefacts", model_name, "data")
      datasets = SPLITS.to_h do |split|
        path = File.join(data_dir, "#{split}.yml")
        raise ArgumentError, "missing dataset: #{path}" unless File.file?(path)

        [split, Dataset.load(path)]
      end

      export_dir = File.join(root, "artefacts", model_name, "export")
      FileUtils.mkdir_p(export_dir)
      SPLITS.map do |split|
        rows = datasets.fetch(split).records.flat_map do |record|
          record[:messages].each_slice(2).map do |user_message, assistant_message|
            "#{record[:id]} | #{user_message[:content]} | #{assistant_message[:content]}"
          end
        end
        path = File.join(export_dir, "#{split}.txt")
        File.write(path, rows.empty? ? "" : "#{rows.join("\n")}\n")
        path
      end
    end
  end
end

if $PROGRAM_NAME == __FILE__
  unless ARGV.length == 1
    abort "Usage: bin/data_export MODEL_NAME"
  end

  begin
    NanoLLM::DatasetRowsCLI.export_model_rows(ARGV.first).each do |path|
      puts "Exported: #{path}"
    end
  rescue ArgumentError => error
    abort error.message
  end
end
