require "fileutils"
require "yaml"

module NanoLLM
  module DataImportCLI
    MODEL_NAME_PATTERN = /\A[a-zA-Z0-9][a-zA-Z0-9._-]*\z/.freeze
    SPLITS = %w[train test validation].freeze
    ROW_DELIMITER = " | "

    def self.import_model_data(model_name, root: File.expand_path("..", __dir__))
      unless model_name.is_a?(String) && MODEL_NAME_PATTERN.match?(model_name) && !%w[. ..].include?(model_name)
        raise ArgumentError, "invalid model name"
      end

      import_dir = File.join(root, "artefacts", model_name, "import")
      datasets = SPLITS.to_h do |split|
        path = File.join(import_dir, "#{split}.txt")
        raise ArgumentError, "missing import file: #{path}" unless File.file?(path)

        [split, parse_rows(path)]
      end

      data_dir = File.join(root, "artefacts", model_name, "data")
      FileUtils.mkdir_p(data_dir)
      SPLITS.map do |split|
        path = File.join(data_dir, "#{split}.yml")
        File.write(path, YAML.dump(datasets.fetch(split)))
        path
      end
    end

    def self.parse_rows(path)
      File.readlines(path, chomp: true).each_with_index.filter_map do |line, index|
        next if line.strip.empty?

        id, user_content, assistant_content = line.split(ROW_DELIMITER, 3)&.map(&:strip)
        unless [id, user_content, assistant_content].all? { |field| field && !field.empty? }
          raise ArgumentError, "invalid row in #{path}:#{index + 1}; expected ID | user | assistant"
        end

        {
          "id" => id,
          "messages" => [
            { "role" => "user", "content" => user_content },
            { "role" => "assistant", "content" => assistant_content }
          ]
        }
      end
    end
  end
end

if $PROGRAM_NAME == __FILE__
  unless ARGV.length == 1
    abort "Usage: bin/data_import MODEL_NAME"
  end

  begin
    NanoLLM::DataImportCLI.import_model_data(ARGV.first).each do |path|
      puts "Imported: #{path}"
    end
  rescue ArgumentError => error
    abort error.message
  end
end
