require "minitest/autorun"
require "tmpdir"
require "fileutils"
require_relative "../lib/data_import_cli"
require_relative "../lib/dataset"

class DataImportCLITest < Minitest::Test
  def test_imports_each_split_into_valid_dataset_yaml
    Dir.mktmpdir do |root|
      import_dir = File.join(root, "artefacts", "fixture", "import")
      FileUtils.mkdir_p(import_dir)
      File.write(File.join(import_dir, "train.txt"), "train-0001 | question | answer\n")
      File.write(File.join(import_dir, "test.txt"), "test-0001 | test question | test answer\n")
      File.write(File.join(import_dir, "validation.txt"), "validation-0001 | validation question | validation answer\n")

      paths = NanoLLM::DataImportCLI.import_model_data("fixture", root: root)

      data_dir = File.join(root, "artefacts", "fixture", "data")
      assert_equal %w[train test validation].map { |split| File.join(data_dir, "#{split}.yml") }, paths
      assert_equal "question", NanoLLM::Dataset.load(File.join(data_dir, "train.yml")).records.first[:messages].first[:content]
      assert_equal "test answer", NanoLLM::Dataset.load(File.join(data_dir, "test.yml")).records.first[:messages].last[:content]
      assert_equal "validation-0001", NanoLLM::Dataset.load(File.join(data_dir, "validation.yml")).records.first[:id]
    end
  end

  def test_invalid_input_does_not_write_dataset_files
    Dir.mktmpdir do |root|
      import_dir = File.join(root, "artefacts", "fixture", "import")
      FileUtils.mkdir_p(import_dir)
      File.write(File.join(import_dir, "train.txt"), "not a valid row\n")
      File.write(File.join(import_dir, "test.txt"), "test-0001 | question | answer\n")
      File.write(File.join(import_dir, "validation.txt"), "validation-0001 | question | answer\n")

      assert_raises(ArgumentError) do
        NanoLLM::DataImportCLI.import_model_data("fixture", root: root)
      end
      refute File.exist?(File.join(root, "artefacts", "fixture", "data"))
    end
  end
end
