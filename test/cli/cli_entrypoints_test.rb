# frozen_string_literal: true

require 'minitest/autorun'

class CLIEntrypointsTest < Minitest::Test
  def test_chat_cli_shows_usage_without_model_name
    script = File.expand_path('../../lib/cli/chat_cli.rb', __dir__)
    original_program_name = $PROGRAM_NAME
    original_arguments = ARGV.dup
    ARGV.clear
    $PROGRAM_NAME = script

    _stdout, stderr = capture_io do
      error = assert_raises(SystemExit) { load script }
      assert_equal 1, error.status
    end

    assert_includes stderr, 'Usage: bin/chat'
  ensure
    $PROGRAM_NAME = original_program_name
    ARGV.replace(original_arguments)
  end
end
