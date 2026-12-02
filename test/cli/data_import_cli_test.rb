# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'fileutils'
require_relative '../../lib/cli/data_import_cli'
require_relative '../../lib/data/dataset'

class DataImportCLITest < Minitest::Test
  def test_imports_each_split_into_valid_dataset_yaml
    Dir.mktmpdir do |root|
      write_import_files(root)
      paths = NanoLLM::DataImportCLI.import_model_data('fixture', root: root)
      assert_equal expected_paths(root), paths
      assert_imported_content(root)
    end
  end

  def test_invalid_input_does_not_write_dataset_files
    Dir.mktmpdir do |root|
      write_import_files(root, invalid: true)
      assert_raises(ArgumentError) do
        NanoLLM::DataImportCLI.import_model_data('fixture', root: root)
      end
      refute File.exist?(data_directory(root))
    end
  end

  def write_import_files(root, invalid: false)
    import_dir = File.join(root, 'artefacts', 'fixture', 'import')
    FileUtils.mkdir_p(import_dir)
    train_row = invalid ? "not a valid row\n" : "train-0001 | question | answer\n"
    File.write(File.join(import_dir, 'train.txt'), train_row)
    File.write(File.join(import_dir, 'test.txt'), "test-0001 | test question | test answer\n")
    File.write(File.join(import_dir, 'validation.txt'), "validation-0001 | validation question | validation answer\n")
  end

  def data_directory(root)
    File.join(root, 'artefacts', 'fixture', 'data')
  end

  def expected_paths(root)
    %w[train test validation].map { |split| File.join(data_directory(root), "#{split}.yml") }
  end

  def assert_imported_content(root)
    dataset = data_directory(root)
    assert_equal 'question', dataset_content(dataset, 'train', :first)
    assert_equal 'test answer', dataset_content(dataset, 'test', :last)
    assert_equal 'validation-0001', NanoLLM::Dataset.load(File.join(dataset, 'validation.yml')).records.first[:id]
  end

  def dataset_content(directory, split, position)
    message = NanoLLM::Dataset.load(File.join(directory, "#{split}.yml")).records.first[:messages].public_send(position)
    message[:content]
  end
end
