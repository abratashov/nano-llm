require "minitest/autorun"
require "tmpdir"
require "yaml"
require_relative "../lib/dataset"

class DatasetTest < Minitest::Test
  def sample
    [{ "id" => "sample-1", "messages" => [
      { "role" => "user", "content" => "What is Ruby?" },
      { "role" => "assistant", "content" => "Ruby is a programming language." }
    ] }]
  end


  def test_accepts_valid_conversation
    dataset = NanoLLM::Dataset.new(sample)
    assert_equal 1, dataset.records.length
    assert_equal ["What is Ruby?", "Ruby is a programming language."], dataset.texts
  end

  def test_loads_yaml_file
    Dir.mktmpdir do |dir|
      path = File.join(dir, "dataset.yml")
      File.write(path, YAML.dump(sample))
      assert_equal 1, NanoLLM::Dataset.load(path).records.length
    end
  end


  def test_rejects_non_array
    assert_raises(ArgumentError) { NanoLLM::Dataset.new({}) }
  end

  def test_rejects_missing_id
    record = sample.first.dup
    record.delete("id")
    assert_raises(ArgumentError) { NanoLLM::Dataset.new([record]) }
  end

  def test_rejects_invalid_role
    data = sample
    data.first["messages"][0]["role"] = "system"
    assert_raises(ArgumentError) { NanoLLM::Dataset.new(data) }
  end

  def test_rejects_empty_content
    data = sample
    data.first["messages"][0]["content"] = "  "
    assert_raises(ArgumentError) { NanoLLM::Dataset.new(data) }
  end

  def test_rejects_wrong_order
    data = sample
    data.first["messages"].reverse!
    assert_raises(ArgumentError) { NanoLLM::Dataset.new(data) }
  end

  def test_rejects_non_alternating_roles
    data = sample
    data.first["messages"].insert(1, { "role" => "user", "content" => "Another question" })
    assert_raises(ArgumentError) { NanoLLM::Dataset.new(data) }
  end
end
