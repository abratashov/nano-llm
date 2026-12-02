require "minitest/autorun"
require "tmpdir"
require "fileutils"
require "yaml"
require_relative "../lib/dataset_rows_cli"

class DatasetRowsCLITest < Minitest::Test
  def test_exports_each_user_assistant_pair_to_split_files
    Dir.mktmpdir do |root|
      data_dir = File.join(root, "artefacts", "fixture", "data")
      FileUtils.mkdir_p(data_dir)
      write_split(data_dir, "train", [
        record("train-1", [
          ["user", "question one"], ["assistant", "answer one"],
          ["user", "question two"], ["assistant", "answer two"]
        ])
      ])
      write_split(data_dir, "test", [
        record("test-1", [["user", "test question"], ["assistant", "test answer"]])
      ])
      write_split(data_dir, "validation", [
        record("validation-1", [["user", "validation question"], ["assistant", "validation answer"]])
      ])

      paths = NanoLLM::DatasetRowsCLI.export_model_rows("fixture", root: root)

      export_dir = File.join(root, "artefacts", "fixture", "export")
      assert_equal %w[train test validation].map { |split| File.join(export_dir, "#{split}.txt") }, paths

      assert_equal <<~ROWS, File.read(File.join(export_dir, "train.txt"))
        train-1 | question one | answer one
        train-1 | question two | answer two
      ROWS

      assert_equal "test-1 | test question | test answer\n", File.read(File.join(export_dir, "test.txt"))
      assert_equal <<~ROWS, File.read(File.join(export_dir, "validation.txt"))
        validation-1 | validation question | validation answer
      ROWS
    end
  end

  private

  def write_split(data_dir, name, records)
    File.write(File.join(data_dir, "#{name}.yml"), YAML.dump(records))
  end

  def record(id, messages)
    {
      "id" => id,
      "messages" => messages.map do |role, content|
        { "role" => role, "content" => content }
      end
    }
  end
end
