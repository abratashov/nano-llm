# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'fileutils'
require 'yaml'
require_relative '../../lib/cli/dataset_rows_cli'

class DatasetRowsCLITest < Minitest::Test
  def test_exports_each_user_assistant_pair_to_split_files
    Dir.mktmpdir do |root|
      write_fixtures(root)
      paths = NanoLLM::DatasetRowsCLI.export_model_rows('fixture', root: root)
      assert_equal expected_paths(root), paths
      assert_exported_contents(root)
    end
  end

  private

  def write_fixtures(root)
    data_dir = File.join(root, 'artefacts', 'fixture', 'data')
    FileUtils.mkdir_p(data_dir)
    write_split(data_dir, 'train', [record('train-1', train_messages)])
    write_split(data_dir, 'test', [record('test-1', [['user', 'test question'], ['assistant', 'test answer']])])
    write_split(data_dir, 'validation', [record('validation-1', validation_messages)])
  end

  def validation_messages
    [['user', 'validation question'], ['assistant', 'validation answer']]
  end

  def train_messages
    [['user', 'question one'], ['assistant', 'answer one'],
     ['user', 'question two'], ['assistant', 'answer two']]
  end

  def expected_paths(root)
    export_dir = File.join(root, 'artefacts', 'fixture', 'export')
    %w[train test validation].map { |split| File.join(export_dir, "#{split}.txt") }
  end

  def assert_exported_contents(root)
    export_dir = File.join(root, 'artefacts', 'fixture', 'export')
    assert_equal "train-1 | question one | answer one\ntrain-1 | question two | answer two\n",
                 File.read(File.join(export_dir, 'train.txt'))
    assert_equal "test-1 | test question | test answer\n", File.read(File.join(export_dir, 'test.txt'))
    assert_equal "validation-1 | validation question | validation answer\n",
                 File.read(File.join(export_dir, 'validation.txt'))
  end

  def write_split(data_dir, name, records)
    File.write(File.join(data_dir, "#{name}.yml"), YAML.dump(records))
  end

  def record(id, messages)
    {
      'id' => id,
      'messages' => messages.map do |role, content|
        { 'role' => role, 'content' => content }
      end
    }
  end
end
