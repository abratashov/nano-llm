# frozen_string_literal: true

require 'fileutils'
require 'yaml'

module NanoLLM
  module DataImportCLI
    MODEL_NAME_PATTERN = /\A[a-zA-Z0-9][a-zA-Z0-9._-]*\z/
    SPLITS = %w[train test validation].freeze
    ROW_DELIMITER = ' | '

    def self.import_model_data(model_name, root: File.expand_path('../..', __dir__))
      validate_model_name!(model_name)
      import_dir = File.join(root, 'artefacts', model_name, 'import')
      datasets = load_import_datasets(import_dir)
      write_datasets(root, model_name, datasets)
    end

    def self.validate_model_name!(model_name)
      valid = model_name.is_a?(String) && MODEL_NAME_PATTERN.match?(model_name) && !%w[. ..].include?(model_name)
      raise ArgumentError, 'invalid model name' unless valid
    end

    def self.load_import_datasets(import_dir)
      SPLITS.to_h do |split|
        path = File.join(import_dir, "#{split}.txt")
        raise ArgumentError, "missing import file: #{path}" unless File.file?(path)

        [split, parse_rows(path)]
      end
    end

    def self.write_datasets(root, model_name, datasets)
      data_dir = File.join(root, 'artefacts', model_name, 'data')
      FileUtils.mkdir_p(data_dir)
      SPLITS.map do |split|
        path = File.join(data_dir, "#{split}.yml")
        File.write(path, YAML.dump(datasets.fetch(split)))
        path
      end
    end

    def self.parse_rows(path)
      File.readlines(path, chomp: true).each_with_index.filter_map { |line, index| parse_row(line, path, index) }
    end

    def self.parse_row(line, path, index)
      return if line.strip.empty?

      id, user_content, assistant_content = line.split(ROW_DELIMITER, 3)&.map(&:strip)
      valid_fields = [id, user_content, assistant_content].all? { |field| field && !field.empty? }
      raise ArgumentError, "invalid row in #{path}:#{index + 1}; expected ID | user | assistant" unless valid_fields

      imported_record(id, user_content, assistant_content)
    end

    def self.imported_record(id, user_content, assistant_content)
      {
        'id' => id,
        'messages' => [
          { 'role' => 'user', 'content' => user_content },
          { 'role' => 'assistant', 'content' => assistant_content }
        ]
      }
    end
  end
end

if $PROGRAM_NAME == __FILE__
  abort 'Usage: bin/data_import MODEL_NAME' unless ARGV.length == 1

  begin
    NanoLLM::DataImportCLI.import_model_data(ARGV.first).each do |path|
      puts "Imported: #{path}"
    end
  rescue ArgumentError => e
    abort e.message
  end
end
