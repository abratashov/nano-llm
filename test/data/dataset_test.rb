# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'yaml'
require_relative '../../lib/data/dataset'

class DatasetTest < Minitest::Test
  def valid_record(content = "  Hello\n\tworld  ")
    { 'id' => 'sample', 'messages' => [
      { 'role' => 'user', 'content' => content },
      { 'role' => 'assistant', 'content' => 'A response.' }
    ] }
  end

  def test_normalizes_whitespace_and_reports_statistics
    dataset = NanoLLM::Dataset.new([valid_record])
    assert_equal 'Hello world', dataset.records.first[:messages].first[:content]
    assert_statistics(dataset.statistics)
  end

  def assert_statistics(statistics)
    assert_equal 1, statistics[:records]
    assert_equal 2, statistics[:messages]
    assert_equal 4, statistics[:total_words]
    assert_equal 2.0, statistics[:average_words_per_message]
  end

  def test_rejects_empty_content_after_normalization
    assert_raises(ArgumentError) { NanoLLM::Dataset.new([valid_record(" \n\t ")]) }
  end

  def test_rejects_invalid_conversation_structure
    bad = valid_record
    bad['messages'][1]['role'] = 'user'
    assert_raises(ArgumentError) { NanoLLM::Dataset.new([bad]) }
  end
end
